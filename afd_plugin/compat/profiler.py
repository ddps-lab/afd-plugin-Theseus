# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Plugin-owned CUDA profiler helpers for AFD GPU runners."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from vllm.logger import init_logger

if TYPE_CHECKING:
    import torch

# Under the vllm logger tree so the INFO lines reach the server log like the
# connectors' (a bare module logger is not configured by vLLM and was silent).
logger = init_logger(f"vllm.{__name__}")

AFDGPUProfilerRole = Literal["attention", "ffn"]

_ENV_PREFIX: Final[dict[AFDGPUProfilerRole, str]] = {
    "attention": "AFD_GPU_ATTENTION_PROFILER",
    "ffn": "AFD_GPU_FFN_PROFILER",
}
_DEFAULT_DIR: Final[dict[AFDGPUProfilerRole, str]] = {
    "attention": "./profiler_logs/attn",
    "ffn": "./profiler_logs/ffn",
}
_DEFAULT_WAIT_STEPS: Final[int] = 2500
_DEFAULT_WARMUP_STEPS: Final[int] = 1
_DEFAULT_ACTIVE_STEPS: Final[int] = 10
_DEFAULT_REPEAT: Final[int] = 1
_DEFAULT_SKIP_FIRST_STEPS: Final[int] = 0
_VLLM_TORCH_PROFILER_DIR_ENV: Final[str] = "VLLM_TORCH_PROFILER_DIR"


@dataclass(frozen=True)
class AFDGPUProfilerConfig:
    enabled: bool
    wait: int
    warmup: int
    active: int
    repeat: int
    skip_first: int
    trace_dir: str
    # When set, the profiler (and its wait/warmup/active schedule) starts at
    # the first step on which this file exists instead of at runner init.
    trigger: str | None = None
    # Python call stacks of the CPU ops (and Python function events); for
    # finding where Python time goes, at a much higher profiling overhead.
    with_stack: bool = False


def afd_gpu_profiler_config(role: AFDGPUProfilerRole) -> AFDGPUProfilerConfig:
    """Read plugin-owned profiler settings for an AFD GPU runner role."""

    prefix = _ENV_PREFIX[role]
    return AFDGPUProfilerConfig(
        enabled=_env_bool(f"{prefix}_ENABLE", default=False),
        wait=_env_int(f"{prefix}_WAIT", default=_DEFAULT_WAIT_STEPS),
        warmup=_env_int(f"{prefix}_WARMUP", default=_DEFAULT_WARMUP_STEPS),
        active=_env_int(f"{prefix}_ACTIVE", default=_DEFAULT_ACTIVE_STEPS),
        repeat=_env_int(f"{prefix}_REPEAT", default=_DEFAULT_REPEAT),
        skip_first=_env_int(
            f"{prefix}_SKIP_FIRST",
            default=_DEFAULT_SKIP_FIRST_STEPS,
        ),
        trace_dir=_env_dir(f"{prefix}_DIR", default=_DEFAULT_DIR[role]),
        trigger=os.getenv(f"{prefix}_TRIGGER") or None,
        with_stack=_env_bool(f"{prefix}_WITH_STACK", default=False),
    )


class TriggeredProfiler:
    """A torch profiler that starts each time a trigger file appears.

    The step-counted schedule of a profiler started at runner init lands
    wherever the request mix puts it; a run script can instead create the
    trigger file in every Attention and FFN pod once the load it wants to see
    is running, and all roles then record the same steps from there on.

    One trigger runs the schedule once and stops the profiler. Removing the
    file re-arms it, so the next time the file exists a fresh profiler runs
    the schedule again (several windows in one server lifetime).
    """

    def __init__(
        self,
        make_profiler: Callable[[], torch.profiler.profile],
        trigger: str,
        role: AFDGPUProfilerRole,
        schedule_steps: int,
    ) -> None:
        self.make_profiler = make_profiler
        self.trigger = trigger
        self.role = role
        self.schedule_steps = schedule_steps
        self.profiler: torch.profiler.profile | None = None
        self.started = False
        self.armed = True
        self.steps = 0

    def step(self) -> None:
        if self.started:
            assert self.profiler is not None
            self.profiler.step()
            self.steps += 1
            if self.steps >= self.schedule_steps:
                # The schedule is over and its trace is written.
                self.profiler.stop()
                self.started = False
                self.armed = False
                logger.info(
                    "AFD GPU %s profiler finished after %d steps; remove %s to re-arm",
                    self.role,
                    self.steps,
                    self.trigger,
                )
        elif not self.armed:
            if not os.path.exists(self.trigger):
                self.armed = True
        elif os.path.exists(self.trigger):
            self.profiler = self.make_profiler()
            self.profiler.start()
            self.started = True
            self.steps = 0
            logger.info(
                "AFD GPU %s profiler started: %s exists",
                self.role,
                self.trigger,
            )

    def stop(self) -> None:
        if self.started and self.profiler is not None:
            self.profiler.stop()


def create_afd_gpu_profiler(
    role: AFDGPUProfilerRole,
) -> torch.profiler.profile | TriggeredProfiler | None:
    """Create a torch profiler when the plugin-owned env enables it.

    With ``<prefix>_TRIGGER`` set, the profiler is returned unstarted inside a
    ``TriggeredProfiler`` and runs its schedule each time the file appears.
    """

    config = afd_gpu_profiler_config(role)
    if not config.enabled:
        return None

    import torch

    logger.info(
        "AFD GPU %s profiler enabled. Traces will be saved to: %s",
        role,
        config.trace_dir,
    )

    def make_profiler() -> torch.profiler.profile:
        return torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=config.wait,
                warmup=config.warmup,
                active=config.active,
                repeat=config.repeat,
                skip_first=config.skip_first,
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(config.trace_dir),
            record_shapes=True,
            profile_memory=False,
            with_stack=config.with_stack,
            # vLLM DBO runs each micro-batch on its own Python thread, started
            # per forward; by default the profiler records ops of the starting
            # thread only, so the micro-batches' ranges and ops would be missing.
            experimental_config=torch.profiler._ExperimentalConfig(
                profile_all_threads=True,
            ),
        )

    if config.trigger is not None:
        logger.info(
            "AFD GPU %s profiler waits for %s before its schedule starts",
            role,
            config.trigger,
        )
        schedule_steps = config.skip_first + max(config.repeat, 1) * (
            config.wait + config.warmup + config.active
        )
        return TriggeredProfiler(make_profiler, config.trigger, role, schedule_steps)
    profiler = make_profiler()
    profiler.start()
    return profiler


def step_afd_gpu_profiler(
    profiler: torch.profiler.profile | TriggeredProfiler | None,
) -> None:
    if profiler is not None:
        profiler.step()


def stop_afd_gpu_profiler(
    profiler: torch.profiler.profile | TriggeredProfiler | None,
) -> None:
    if profiler is not None:
        profiler.stop()


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {value!r}")


def _env_int(name: str, *, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _env_dir(name: str, *, default: str) -> str:
    return os.getenv(name) or os.getenv(_VLLM_TORCH_PROFILER_DIR_ENV) or default


__all__ = [
    "AFDGPUProfilerConfig",
    "TriggeredProfiler",
    "afd_gpu_profiler_config",
    "create_afd_gpu_profiler",
    "step_afd_gpu_profiler",
    "stop_afd_gpu_profiler",
]
