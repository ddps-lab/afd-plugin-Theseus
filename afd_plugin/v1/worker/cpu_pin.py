# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD_ATTN_CPU_PIN=1 (Attention; unset or 0: nothing changes): one physical
core for the threads that run the attention stages, the process's other
threads off it.

The stages run on the thread that calls ``execute_model`` and on the
micro-batch threads it starts every step (``UBatchWrapper._run_ubatches``);
those take its CPUs, and they take turns (one runs while the other waits), so
one core carries them all. At the first ``execute_model`` that thread gets
both logical CPUs of one physical core of the process's CPU set, and every
other thread gets the rest of the set. The core: one with no interrupt of the
network interface (the default route's, /proc/net/route) on its CPUs (the
interrupts' effective affinity), else the one with the fewest of those
interrupts and NET_RX softirqs so far. With fewer than two physical cores
nothing is pinned. At every later ``execute_model`` the threads that were not
there at the previous one (started by any thread meanwhile) are moved off the
core. Every decision and every thread's CPUs after the pin are logged, with
the process and its parent (the API server, whose CPUs are not changed).
"""

from __future__ import annotations

import os
import threading

from vllm.logger import init_logger

logger = init_logger(f"vllm.{__name__}")

CPU_PIN = os.environ.get("AFD_ATTN_CPU_PIN", "0") == "1"
# Threads moved after the pin that are logged one by one (the rest counted).
_MOVES_LOGGED = 16


def _cpus(text: str) -> set[int]:
    """CPUs of a kernel CPU list ("0-3,8,10-11")."""
    out: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def _cpu_text(cpus: set[int]) -> str:
    return ",".join(str(c) for c in sorted(cpus))


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _physical_cores(cpus: set[int]) -> list[set[int]]:
    """The CPU set as physical cores (SMT siblings together)."""
    cores: list[set[int]] = []
    for cpu in sorted(cpus):
        if any(cpu in core for core in cores):
            continue
        siblings = _cpus(
            _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        )
        cores.append(siblings & cpus)
    return cores


def _route_ifname() -> str:
    """The default route's interface (the lowest metric), "" if none."""
    best = ("", -1)
    for line in _read("/proc/net/route").splitlines()[1:]:
        fields = line.split()
        if fields[1] != "00000000":
            continue
        metric = int(fields[6])
        if best[1] < 0 or metric < best[1]:
            best = (fields[0], metric)
    return best[0]


def _nic_interrupts(ifname: str) -> tuple[set[int], dict[int, int]]:
    """CPUs that the interface's interrupts are delivered to (effective
    affinity, else the allowed one) and the interrupt counts per CPU."""
    lines = _read("/proc/interrupts").splitlines()
    columns = [int(name[3:]) for name in lines[0].split()]
    targets: set[int] = set()
    counts: dict[int, int] = {}
    for line in lines[1:]:
        irq, _, rest = line.partition(":")
        if not irq.strip().isdigit() or ifname not in rest:
            continue
        for cpu, count in zip(columns, rest.split()[: len(columns)], strict=True):
            counts[cpu] = counts.get(cpu, 0) + int(count)
        base = f"/proc/irq/{irq.strip()}/"
        try:
            targets |= _cpus(_read(base + "effective_affinity_list"))
        except OSError:
            targets |= _cpus(_read(base + "smp_affinity_list"))
    return targets, counts


def _net_rx() -> dict[int, int]:
    """NET_RX softirqs per CPU so far."""
    lines = _read("/proc/softirqs").splitlines()
    columns = [int(name[3:]) for name in lines[0].split()]
    for line in lines[1:]:
        name, _, rest = line.partition(":")
        if name.strip() == "NET_RX":
            return dict(zip(columns, map(int, rest.split()), strict=True))
    return {}


def _threads() -> set[int]:
    return {int(tid) for tid in os.listdir("/proc/self/task")}


def _thread_table() -> str:
    """Every thread's id, name and allowed CPUs."""
    rows = []
    for tid in sorted(_threads()):
        try:
            name = _read(f"/proc/self/task/{tid}/comm").strip()
            cpus = _cpu_text(os.sched_getaffinity(tid))
        except OSError:
            continue
        rows.append(f"{tid}:{name}:{cpus}")
    return " ".join(rows)


class StageCorePin:
    """AFD_ATTN_CPU_PIN: called at the start of every ``execute_model``."""

    def __init__(self) -> None:
        self._tid: int | None = None
        self._rest: set[int] = set()
        self._known: set[int] = set()
        self._moves = 0
        self._done = False

    def step(self) -> None:
        if self._done:
            return
        if self._tid is None:
            self._pin()
            return
        if threading.get_native_id() != self._tid:
            logger.warning(
                "AFD_ATTN_CPU_PIN: execute_model on thread %d, not %d; "
                "new threads are no longer moved",
                threading.get_native_id(),
                self._tid,
            )
            self._done = True
            return
        now = _threads()
        for tid in now - self._known:
            if tid == self._tid:
                continue
            try:
                os.sched_setaffinity(tid, self._rest)
            except OSError:
                continue  # the thread is gone
            self._moves += 1
            if self._moves <= _MOVES_LOGGED:
                logger.info(
                    "AFD_ATTN_CPU_PIN: new thread %d moved to CPUs %s (%d moved)",
                    tid,
                    _cpu_text(self._rest),
                    self._moves,
                )
        self._known = now

    def _pin(self) -> None:
        tid = threading.get_native_id()
        allowed = os.sched_getaffinity(0)
        cores = _physical_cores(allowed)
        if len(cores) < 2:
            logger.warning(
                "AFD_ATTN_CPU_PIN: not pinned: %d physical core(s) in CPUs %s "
                "(the stage threads need one and the other threads one more)",
                len(cores),
                _cpu_text(allowed),
            )
            self._done = True
            return
        ifname = _route_ifname()
        targets: set[int] = set()
        counts: dict[int, int] = {}
        if ifname:
            targets, counts = _nic_interrupts(ifname)
        net_rx = _net_rx()

        def load(core: set[int]) -> tuple[bool, int]:
            busy = sum(counts.get(c, 0) + net_rx.get(c, 0) for c in core)
            return bool(core & targets), busy

        stage = min(cores, key=load)
        self._rest = allowed - stage
        self._tid = tid
        for other in _threads():
            if other == tid:
                continue
            try:
                os.sched_setaffinity(other, self._rest)
            except OSError:
                continue
        os.sched_setaffinity(0, stage)
        self._known = _threads()
        parent = os.getppid()
        logger.info(
            "AFD_ATTN_CPU_PIN: stage threads (thread %d and the micro-batch "
            "threads it starts) on CPUs %s; other threads of process %d (%s) "
            "on CPUs %s; parent process %d (%s) not moved, on CPUs %s; "
            "interface %s, its interrupts on CPUs %s; cores (CPUs: has its "
            "interrupts, its interrupts + NET_RX so far) %s",
            tid,
            _cpu_text(stage),
            os.getpid(),
            _read("/proc/self/comm").strip(),
            _cpu_text(self._rest),
            parent,
            _read(f"/proc/{parent}/comm").strip(),
            _cpu_text(os.sched_getaffinity(parent)),
            ifname or "-",
            _cpu_text(targets) or "-",
            " ".join(
                f"{_cpu_text(core)}:{int(load(core)[0])},{load(core)[1]}"
                for core in cores
            ),
        )
        logger.info("AFD_ATTN_CPU_PIN: threads %s", _thread_table())
