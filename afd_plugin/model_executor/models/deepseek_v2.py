# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek V2 AFD model wrapper.

The wrapper constructs and loads only the model components required by each
AFD role. Shared embedding, normalization, and output components remain
available where required by the model lifecycle. The forward path transfers
hidden states between the Attention and FFN roles through the AFD connector.
"""

import os
from collections.abc import Iterable, Iterator
from typing import Any, TypeAlias

import torch
import torch.nn as nn
from transformers import DeepseekV2Config, DeepseekV3Config, GlmMoeDsaConfig
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.layers.fused_moe.router.router_factory import (
    create_fused_moe_router,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models import deepseek_v2 as native

from afd_plugin.config import AFD_ASYNC_CONNECTOR, AFDConfig, parse_afd_config
from afd_plugin.connectors import (
    AFDExpertRoutingSpec,
    AFDF2ATransferPayload,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.delta_dispatch import (
    AttentionDeltaState,
    CombineConfig,
    DeltaDispatchConfig,
    FFNDeltaState,
    format_levels_from_vllm_config,
)
from afd_plugin.model_executor.models import get_afd_metadata_from_forward_context
from afd_plugin.model_executor.models.attention_full_graph import (
    ATTN_FORCE_SPLITS,
    ATTN_GRAPH_FULL,
    ATTN_GRAPH_FULL_VERIFY,
    ATTN_GRAPH_STEP_INPUTS,
    SLOT_INPUT,
    STEP_INPUTS_FROM,
    FullAttentionGraphs,
    force_one_split,
    kv_layer_connector,
)
from afd_plugin.model_executor.models.routed_moe import (
    ResidualRecordingRMSNorm,
    RoutedExpertsProxy,
    _current_stage_idx,
    is_routed_afd,
    routed_moe_forward,
    run_prerouted_experts,
)
from afd_plugin.model_executor.models.segment_graphs import (
    GRAPH_ROW_STEP,
    SegmentGraphs,
    SegmentGraphVerifier,
)
from afd_plugin.v1.worker.dbo import maybe_apply_dbo_yield

logger = init_logger(f"vllm.{__name__}")

_DeepseekAdapterConfig: TypeAlias = (
    DeepseekV2Config | DeepseekV3Config | GlmMoeDsaConfig
)


def _is_moe_layer(config: _DeepseekAdapterConfig, layer_idx: int) -> bool:
    moe_layer_freq = getattr(config, "moe_layer_freq", 1)
    return (
        config.n_routed_experts is not None
        and layer_idx >= config.first_k_dense_replace
        and layer_idx % moe_layer_freq == 0
    )


# AFD_ROUTER_PLAIN_TOPK=1: with a single expert group (n_group = topk_group = 1)
# the Attention-side router picks the top-k experts with the plain top-k router
# (one topk_softmax kernel) instead of the torch.compile'd grouped top-k, which
# computes the same choice with a dozen small ops and a Dynamo guard check per
# call. The plain router returns the experts sorted by score; grouped top-k
# leaves them unsorted, so the FFN sums the same experts in another order.
_ROUTER_PLAIN_TOPK = os.environ.get("AFD_ROUTER_PLAIN_TOPK", "0") == "1"

# AFD_ATTN_GRAPH=1: the Attention role replays the GPU-only pieces of a routed
# MoE layer from CUDA graphs (segment_graphs.py) instead of launching their ops
# one by one; the host steps of the layer stay eager.
_ATTN_GRAPH = os.environ.get("AFD_ATTN_GRAPH", "0") == "1"
# AFD_ATTN_GRAPH_DELTA=1 (with AFD_ATTN_GRAPH=1): the pre/post-attention
# graphs also under delta dispatch. A replay runs the post-attention norm
# without its Python record of the residual h', so the layer records the h'
# the replay returned.
_ATTN_GRAPH_DELTA = os.environ.get("AFD_ATTN_GRAPH_DELTA", "0") == "1"
# AFD_NIXL_STAGELOG_SUB=1 (with AFD_NIXL_STAGELOG): the graphed layer marks its
# attention op and post-attention graph in the connector's stage log.
_STAGE_SUB = bool(os.environ.get("AFD_NIXL_STAGELOG")) and (
    os.environ.get("AFD_NIXL_STAGELOG_SUB", "0") == "1"
)

_ATTENTION_ROLE = frozenset(("attention",))
_FFN_ROLE = frozenset(("ffn",))
_BOTH_ROLES = frozenset(("attention", "ffn"))


def _weight_layer_path(name: str) -> tuple[int, str, tuple[str, ...]] | None:
    """Return ``(layer index, stage, remainder)`` for a decoder weight."""
    parts = name.split(".")
    for marker_idx, part in enumerate(parts[:-2]):
        if part != "layers":
            continue
        try:
            layer_idx = int(parts[marker_idx + 1])
        except ValueError:
            continue
        return layer_idx, parts[marker_idx + 2], tuple(parts[marker_idx + 3 :])
    return None


def _checkpoint_weight_roles(
    name: str,
    config: _DeepseekAdapterConfig,
    *,
    compute_gate_on_attention: bool,
    routed: bool = False,
) -> frozenset[str]:
    """Classify one native checkpoint path by its AFD execution owner."""
    layer_path = _weight_layer_path(name)
    if layer_path is None:
        return _BOTH_ROLES

    layer_idx, stage, remainder = layer_path
    if stage == "self_attn":
        return _ATTENTION_ROLE
    if stage != "mlp":
        return _BOTH_ROLES

    if not _is_moe_layer(config, layer_idx):
        return _ATTENTION_ROLE if compute_gate_on_attention else _FFN_ROLE

    if routed:
        # One-hop routed connector: the gate and the shared experts live on
        # Attention, only the routed experts live on FFN.
        is_routed_experts = bool(remainder) and remainder[0] == "experts"
        return _FFN_ROLE if is_routed_experts else _ATTENTION_ROLE

    is_moe_gate = bool(remainder) and remainder[0] == "gate"
    if is_moe_gate and compute_gate_on_attention:
        return _BOTH_ROLES
    return _FFN_ROLE


def delta_dispatch_configs(
    vllm_config: VllmConfig,
) -> tuple[DeltaDispatchConfig, CombineConfig]:
    """The delta dispatch and combine compression settings of ``vllm_config``;
    combine compression needs delta dispatch (its rows carry the tokens)."""
    delta = DeltaDispatchConfig.from_vllm_config(vllm_config)
    combine = CombineConfig.from_vllm_config(vllm_config)
    levels = format_levels_from_vllm_config(vllm_config)
    if any(lv.combine.enabled and not lv.dispatch.enabled for lv in levels):
        raise ValueError(
            "combine compression needs delta dispatch (mode full_bf16 sends "
            "the same bf16 x as off)"
        )
    return delta, combine


def norm_from_residual(norm: nn.Module, out: torch.Tensor, h: torch.Tensor) -> None:
    """Write ``Norm(h)`` into ``out`` the way the Attention side computes it.

    The Attention side normalizes ``h'`` in the fused add + norm of
    ``post_attention_layernorm(x, residual)``. Calling the same module with a
    zero input and ``h`` as the residual runs that kernel on the same values
    (``0 + h = h``), so the result matches it bit for bit; the plain norm is
    another kernel whose reduction order differs. ``h`` is rewritten in place
    with the same values.
    """
    out.zero_()
    normed, _ = norm(out, h)
    out.copy_(normed)


def _iter_role_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    role: str,
    config: _DeepseekAdapterConfig,
    compute_gate_on_attention: bool,
    routed: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Consume a checkpoint iterator once and retain this role's paths."""
    for name, loaded_weight in weights:
        if role in _checkpoint_weight_roles(
            name,
            config,
            compute_gate_on_attention=compute_gate_on_attention,
            routed=routed,
        ):
            yield name, loaded_weight


class RemoteFFNProxy(nn.Module):
    """Parameter-free FFN stage executed through the AFD connector."""

    def __init__(self, *, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._send_and_receive(hidden_states)

    def _send_and_receive(
        self,
        hidden_states: torch.Tensor,
        **send_kwargs: torch.Tensor,
    ) -> torch.Tensor:
        afd_metadata = get_afd_metadata_from_forward_context()
        if afd_metadata is None:
            raise RuntimeError("RemoteFFNProxy requires AFD forward metadata")
        forward_context = get_forward_context()
        stage_idx = int(
            getattr(forward_context, "ubatch_idx", afd_metadata.stage_idx),
        )
        afd_metadata.stage_idx = stage_idx
        metadata = AFDTransferMetadata.create_attention_metadata(
            layer_idx=self.layer_idx,
            stage_idx=stage_idx,
            seq_len=int(hidden_states.shape[0]),
        )
        context = AFDTransferContext(metadata=metadata)
        afd_metadata.connector.send_attn_output(
            hidden_states,
            context,
            **send_kwargs,
        )
        hidden_states = maybe_apply_dbo_yield(
            hidden_states,
            role="attention",
        )
        return afd_metadata.connector.recv_ffn_output(
            ref_tensor=hidden_states,
            ubatch_idx=stage_idx,
        )


class AFDAttentionFusedMoE(RemoteFFNProxy):
    """Parameter-free native-MoE experts proxy for the Attention runtime."""

    def __init__(
        self,
        *,
        layer_idx: int,
        is_internal_router: bool,
    ) -> None:
        super().__init__(layer_idx=layer_idx)
        self.is_internal_router = is_internal_router

    # Native FusedMoE passes router_logits at this boundary; only the proxy's
    # transport is reused, not its hidden-states-only forward contract.
    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids is not None:
            raise NotImplementedError(
                "experts-boundary input_ids transport is not implemented",
            )
        send_kwargs = (
            {} if self.is_internal_router else {"router_logits": router_logits}
        )
        return self._send_and_receive(hidden_states, **send_kwargs)

    def update_expert_map(self) -> None:
        """Satisfy the native EPLB model interface without local experts."""


class GateOnlyRemoteMoE(RemoteFFNProxy):
    """Attention-side MoE gate with experts delegated to the FFN role."""

    def __init__(
        self,
        *,
        config: _DeepseekAdapterConfig,
        layer_idx: int,
        prefix: str,
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__(layer_idx=layer_idx)
        self.vllm_config = vllm_config
        self.config = config
        self.top_k = int(config.num_experts_per_tok)
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        if getattr(config, "topk_method", None) == "noaux_tc":
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
            )
        else:
            self.gate.e_score_correction_bias = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        from afd_plugin.model_executor.models.npu import (
            deepseek_v2_attention_gate,
        )

        topk_weights, topk_ids, router_logits = (
            deepseek_v2_attention_gate.compute_gate_topk(
                gate=self.gate,
                vllm_config=self.vllm_config,
                config=self.config,
                top_k=self.top_k,
                hidden_states=hidden_states,
            )
        )
        return self._send_and_receive(
            hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            router_logits=router_logits,
        )


class AFDDeepseekV2RemoteExpertsMoE(native.DeepseekV2MoE):
    """Native DeepSeek MoE forward with parameter-free remote experts."""

    # Patch reason: native DeepseekV2MoE constructs local routed/shared experts.
    # Patch functionality: preserve the native MoE forward contract while
    # constructing only the gate owned by Attention and a parameter-free proxy.
    # Signature: AFD-owned; adds layer_idx and compute_gate_on_attention and omits
    # quant_config because no local expert kernel is constructed.
    # Upstream: vLLM v0.26.0, vllm/model_executor/models/deepseek_v2.py
    # Commit: 568afb3a13806beb53bb2e6bd518269357b237c0
    def __init__(
        self,
        *,
        config: _DeepseekAdapterConfig,
        parallel_config: ParallelConfig,
        layer_idx: int,
        prefix: str,
        compute_gate_on_attention: bool,
    ) -> None:
        # ### PATCH START: construct a remote-experts native MoE shell.
        nn.Module.__init__(self)
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        router_dtype = native._get_moe_router_dtype(config)
        if compute_gate_on_attention:
            self.gate = native.GateLinear(
                config.hidden_size,
                config.n_routed_experts,
                out_dtype=router_dtype,
                prefix=f"{prefix}.gate",
            )
            if getattr(config, "topk_method", None) == "noaux_tc":
                self.gate.e_score_correction_bias = nn.Parameter(
                    torch.empty(config.n_routed_experts, dtype=torch.float32),
                )
            else:
                self.gate.e_score_correction_bias = None
        else:
            self.gate = None

        ep_size = native.get_ep_group().device_group.size()
        self.n_routed_experts = int(config.n_routed_experts)
        self.n_shared_experts = int(config.n_shared_experts)
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // ep_size
        self.experts = AFDAttentionFusedMoE(
            layer_idx=layer_idx,
            is_internal_router=not compute_gate_on_attention,
        )
        # ### PATCH END: construct a remote-experts native MoE shell.


class AFDDeepseekV2RoutedAttentionMoE(native.DeepseekV2MoE):
    """Attention-side DeepSeek MoE for the one-hop routed connector.

    Owns the gate, the top-k router and the shared experts under the native
    attribute names (``gate``, ``shared_experts``, ``experts``) so that the
    checkpoint loads unchanged; the routed experts are executed by the FFN
    ranks that own them through ``RoutedExpertsProxy``.
    """

    # Patch reason: native DeepseekV2MoE constructs local routed experts and
    # runs the router inside FusedMoE.
    # Patch functionality: keep the native module layout but replace the
    # local FusedMoE with a parameter-free proxy that dispatches tokens to
    # their owning FFN ranks; the router is the native one.
    # Signature: AFD-owned; adds layer_idx and omits reduce_results.
    # Upstream: vLLM v0.26.0, vllm/model_executor/models/deepseek_v2.py
    # Commit: 568afb3a13806beb53bb2e6bd518269357b237c0
    def __init__(
        self,
        *,
        config: _DeepseekAdapterConfig,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None,
        layer_idx: int,
        prefix: str,
    ) -> None:
        nn.Module.__init__(self)
        del parallel_config  # EPLB and sequence parallelism are not supported.
        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.is_sequence_parallel = False
        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. "
                "Only silu is supported for now."
            )
        self.n_routed_experts = int(config.n_routed_experts)
        self.n_shared_experts = int(config.n_shared_experts or 0)
        self.n_redundant_experts = 0
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_routed_experts
        self.n_local_physical_experts = 0

        self.router_dtype = native._get_moe_router_dtype(config)
        self.gate = native.GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=self.router_dtype,
            prefix=f"{prefix}.gate",
        )
        if getattr(config, "topk_method", None) == "noaux_tc":
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
            )
        else:
            self.gate.e_score_correction_bias = None
        # The same router the native FusedMoE builds. routed_scaling_factor is
        # applied to the routed output (apply_routed_scale_to_output), so the
        # router runs with 1.0 like the native CUDA path.
        num_expert_group = getattr(config, "n_group", 1)
        topk_group = getattr(config, "topk_group", 1)
        use_grouped_topk = not (
            _ROUTER_PLAIN_TOPK and num_expert_group == 1 and topk_group == 1
        )
        if not use_grouped_topk and layer_idx == config.first_k_dense_replace:
            # Once per model (the first MoE layer); info_once is rank-gated.
            logger.info(
                "AFD attention router: plain top-k for a single expert group "
                "(AFD_ROUTER_PLAIN_TOPK)"
            )
        self.router = create_fused_moe_router(
            top_k=int(config.num_experts_per_tok),
            global_num_experts=self.n_routed_experts,
            renormalize=config.norm_topk_prob,
            use_grouped_topk=use_grouped_topk,
            num_expert_group=num_expert_group if use_grouped_topk else None,
            topk_group=topk_group if use_grouped_topk else None,
            scoring_func=getattr(config, "scoring_func", "softmax"),
            routed_scaling_factor=1.0,
            e_score_correction_bias=self.gate.e_score_correction_bias,
        )
        if self.n_shared_experts > 0:
            self.shared_experts = native.DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size * self.n_shared_experts,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=True,
                prefix=f"{prefix}.shared_experts",
            )
        else:
            self.shared_experts = None
        self.experts = RoutedExpertsProxy(layer_idx=layer_idx)
        self.layer_idx = layer_idx
        # AFD_ATTN_GRAPH: set by the model, one instance for all the layers.
        self.shared_graphs: SegmentGraphs | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        shared_experts = self.shared_experts
        if shared_experts is not None and self.shared_graphs is not None:
            shared_experts = self._graphed_shared_experts
        return routed_moe_forward(
            hidden_states,
            gate=self.gate,
            router=self.router,
            proxy=self.experts,
            shared_experts=shared_experts,
            routed_scaling_factor=self.routed_scaling_factor,
            tp_size=self.tp_size,
        )

    def forward_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """``forward`` with the router already run (AFD_ATTN_GRAPH: by the
        layer's post-attention graph)."""
        shared_experts = self.shared_experts
        if shared_experts is not None and self.shared_graphs is not None:
            shared_experts = self._graphed_shared_experts
        return routed_moe_forward(
            hidden_states,
            gate=self.gate,
            router=self.router,
            proxy=self.experts,
            shared_experts=shared_experts,
            routed_scaling_factor=self.routed_scaling_factor,
            tp_size=self.tp_size,
            topk=(topk_weights, topk_ids),
        )

    def _graphed_shared_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.shared_graphs is not None and self.shared_experts is not None
        mlp = self.shared_experts
        return self.shared_graphs.run(
            self.layer_idx,
            _current_stage_idx(),
            lambda h: (mlp(h),),
            [hidden_states],
        )[0]


class AFDDeepseekV2RoutedFFNMoE(native.DeepseekV2MoE):
    """FFN-side DeepSeek MoE for the one-hop routed connector: experts only.

    The gate and the shared experts live on Attention; this module owns the
    native ``experts`` FusedMoE (built with the ``prerouted`` all2all backend)
    and runs it on rows that were routed here with their top-k selection.
    """

    # Patch reason: native DeepseekV2MoE constructs the gate and the shared
    # experts and routes inside FusedMoE.
    # Patch functionality: construct only the routed experts and feed them the
    # routing received from Attention.
    # Signature: AFD-owned; omits reduce_results and apply_routed_scale_to_output.
    # Upstream: vLLM v0.26.0, vllm/model_executor/models/deepseek_v2.py
    # Commit: 568afb3a13806beb53bb2e6bd518269357b237c0
    def __init__(
        self,
        *,
        config: _DeepseekAdapterConfig,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        nn.Module.__init__(self)
        del parallel_config  # EPLB and sequence parallelism are not supported.
        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.ep_group = native.get_ep_group().device_group
        self.ep_rank = native.get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = int(config.n_routed_experts)
        self.n_shared_experts = int(config.n_shared_experts or 0)
        self.is_sequence_parallel = False
        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. "
                "Only silu is supported for now."
            )
        self.router_dtype = native._get_moe_router_dtype(config)
        self.enable_eplb = False
        self.n_redundant_experts = 0
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_routed_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )
        # Gate and shared experts are Attention-owned in the routed layout.
        self.gate = None
        self.shared_experts = None
        self.experts = fused_moe.FusedMoE(
            num_experts=self.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            use_grouped_topk=True,
            num_expert_group=getattr(config, "n_group", 1),
            topk_group=getattr(config, "topk_group", 1),
            prefix=f"{prefix}.experts",
            scoring_func=getattr(config, "scoring_func", "softmax"),
            # Applied on Attention together with the shared experts.
            routed_scaling_factor=1.0,
            enable_eplb=False,
            num_redundant_experts=0,
            is_sequence_parallel=False,
            router_logits_dtype=self.router_dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        raise RuntimeError(
            "routed FFN MoE is driven by compute_routed_experts_output",
        )

    def compute_routed_experts_output(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        a1q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return run_prerouted_experts(
            self.experts,
            hidden_states,
            topk_weights,
            topk_ids,
            a1q_scale,
        )


class AFDDeepseekV2DecoderLayer(native.DeepseekV2DecoderLayer):
    """DeepSeek decoder layer with separable Attention and FFN execution."""

    # AFD_ATTN_GRAPH: (pre-attention, post-attention) graphs shared by the
    # layers, set by the model on the Attention role's eligible layers.
    attn_graphs: tuple[SegmentGraphs, SegmentGraphs] | None = None
    # AFD_ATTN_GRAPH_FULL: the graphs with the decode attention inside, on the
    # same layers (attention_full_graph.py).
    attn_full_graphs: FullAttentionGraphs | None = None

    # Patch reason: native DeepSeek constructs both Attention and FFN modules.
    # Patch functionality: construct only the modules owned by the active AFD role.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.26.0, vllm/model_executor/models/deepseek_v2.py
    # Commit: 568afb3a13806beb53bb2e6bd518269357b237c0
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config: DeepseekV2Config | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        # ### PATCH START: require an explicit AFD role before allocation.
        afd_config = parse_afd_config(vllm_config, validate=False)
        afd_role = afd_config.role

        torch.nn.Module.__init__(self)
        # ### PATCH END

        if config is None:
            config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        moe_layer_freq = getattr(config, "moe_layer_freq", 1)
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_idx = int(prefix.split(sep=".")[-1])
        self.layer_idx = layer_idx

        qk_nope_head_dim = getattr(config, "qk_nope_head_dim", 0)
        qk_rope_head_dim = getattr(config, "qk_rope_head_dim", 0)
        v_head_dim = getattr(config, "v_head_dim", 0)
        kv_lora_rank = getattr(config, "kv_lora_rank", 0)
        use_mha = config.model_type == "deepseek" or all(
            dim == 0 for dim in (qk_nope_head_dim, qk_rope_head_dim)
        )

        self.use_mha = use_mha

        is_moe_layer = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % moe_layer_freq == 0
        )
        # TODO(wentao): enable SP MoE with PP after the PP boundary logic can safely
        # send/receive sequence-parallel hidden_states across stages.
        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe
            and parallel_config.pipeline_parallel_size == 1
            and is_moe_layer
        )

        # ### PATCH START: construct only the stage owned by this AFD role.
        self.vllm_config = vllm_config
        self.config = config
        self.is_moe_layer = is_moe_layer
        self.compute_gate_on_attention = bool(
            afd_config.compute_gate_on_attention,
        )
        # One-hop routed connector: tokens go straight to the FFN ranks that
        # own their experts; the gate and the shared experts stay on Attention.
        self.routed = is_routed_afd(afd_config)
        device_type = native.current_platform.device_type
        self.uses_remote_experts = device_type == "cuda" and self.is_moe_layer
        if (
            afd_role == "attention"
            and self.uses_remote_experts
            and parallel_config.enable_eplb
        ):
            raise RuntimeError(
                "CUDA remote experts do not support EPLB on the Attention role",
            )
        if self.compute_gate_on_attention and device_type not in ("cuda", "npu"):
            raise RuntimeError(
                "DeepSeekV2 compute_gate_on_attention requires CUDA or NPU",
            )
        self.top_k = int(config.num_experts_per_tok)

        if afd_role == "attention":
            attn_cls = (
                native.DeepseekAttention
                if use_mha
                else (
                    native.DeepseekV2MLAAttention
                    if model_config.use_mla
                    else native.DeepseekV2Attention
                )
            )
            self.self_attn = attn_cls(
                vllm_config=vllm_config,
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
                q_lora_rank=getattr(config, "q_lora_rank", None),
                kv_lora_rank=kv_lora_rank,
                max_position_embeddings=max_position_embeddings,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                topk_indices_buffer=topk_indices_buffer,
                reduce_results=not self.use_sequence_parallel_moe,
            )

            if self.uses_remote_experts and self.routed:
                self.mlp = AFDDeepseekV2RoutedAttentionMoE(
                    config=config,
                    parallel_config=parallel_config,
                    quant_config=quant_config,
                    layer_idx=layer_idx,
                    prefix=f"{prefix}.mlp",
                )
            elif self.uses_remote_experts:
                self.mlp = AFDDeepseekV2RemoteExpertsMoE(
                    config=config,
                    parallel_config=parallel_config,
                    layer_idx=layer_idx,
                    prefix=f"{prefix}.mlp",
                    compute_gate_on_attention=self.compute_gate_on_attention,
                )
            elif self.compute_gate_on_attention and self.is_moe_layer:
                self.mlp = GateOnlyRemoteMoE(
                    config=config,
                    layer_idx=layer_idx,
                    prefix=f"{prefix}.mlp",
                    vllm_config=vllm_config,
                )
            elif self.compute_gate_on_attention:
                self.mlp = native.DeepseekV2MLP(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    hidden_act=config.hidden_act,
                    quant_config=quant_config,
                    prefix=f"{prefix}.mlp",
                )
            else:
                self.mlp = RemoteFFNProxy(layer_idx=layer_idx)

        elif afd_role == "ffn":
            self.self_attn = native.PPMissingLayer()
            if self.compute_gate_on_attention and not self.is_moe_layer:
                self.mlp = native.PPMissingLayer()
            elif self.is_moe_layer and self.routed:
                self.mlp = AFDDeepseekV2RoutedFFNMoE(
                    config=config,
                    parallel_config=parallel_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.mlp",
                )
            elif self.is_moe_layer:
                # vLLM models bind FusedMoE at module import time. AFD can import
                # native DeepSeek before vLLM-Ascend patches the package factory,
                # so refresh that binding after platform initialization and before
                # constructing the NPU FFN MoE.
                if device_type == "npu":
                    native.FusedMoE = fused_moe.FusedMoE
                self.mlp = native.DeepseekV2MoE(
                    config=config,
                    parallel_config=parallel_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.mlp",
                    # aiter applies routed_scaling_factor internally
                    apply_routed_scale_to_output=(
                        not native.rocm_aiter_ops.is_fused_moe_enabled()
                    ),
                )
                if self.compute_gate_on_attention and device_type == "cuda":
                    # Keep the native gate parameter and path for loader/model
                    # compatibility, but configure the runner to consume the
                    # router logits transferred from Attention.
                    self.mlp.experts.gate = None
            else:
                self.mlp = native.DeepseekV2MLP(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    hidden_act=config.hidden_act,
                    quant_config=quant_config,
                    prefix=f"{prefix}.mlp",
                )
        # ### PATCH END

        self.input_layernorm = native.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = native.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """AFD_ATTN_GRAPH on the Attention role: the native layer, with the
        GPU-only pieces around the attention op replayed from CUDA graphs
        (residual add + input norm + qkv + rope; o_proj + residual add +
        post-attention norm + gate + top-k). The attention op (KV cache
        write, attention) and the MoE's host steps stay eager. The first
        layer (no residual yet) runs natively."""
        if ATTN_FORCE_SPLITS:
            force_one_split(getattr(getattr(self, "self_attn", None), "attn", None))
        graphs = self.attn_graphs
        if graphs is None or residual is None:
            return super().forward(positions, hidden_states, residual, llama_4_scaling)
        pre, post = graphs
        slot = _current_stage_idx()
        mark = None
        if _STAGE_SUB:
            afd_metadata = get_afd_metadata_from_forward_context()
            assert afd_metadata is not None
            mark = getattr(afd_metadata.connector, "stage_mark", None)
        full = getattr(self, "attn_full_graphs", None)
        if full is not None:
            out = self._forward_full_graph(
                full, slot, mark, positions, hidden_states, residual
            )
            if out is not None:
                return out
        attn = self.self_attn
        q, k, v, residual = pre.run(
            self.layer_idx,
            slot,
            self._graphed_pre_attention,
            [hidden_states, residual, positions],
        )
        if mark is not None:
            mark(slot, 4)
        attn_output = attn.attn(q, k, v)
        if mark is not None:
            mark(slot, 5)
        hidden_states, residual, topk_weights, topk_ids = post.run(
            self.layer_idx,
            slot,
            self._graphed_post_attention,
            [attn_output, residual],
        )
        mlp = self.mlp
        assert isinstance(mlp, AFDDeepseekV2RoutedAttentionMoE)
        if mlp.experts.delta is not None:
            mlp.experts.record_h_prime(residual)
        if mark is not None:
            mark(slot, 6)
        return mlp.forward_routed(hidden_states, topk_weights, topk_ids), residual

    def _forward_full_graph(
        self,
        full: FullAttentionGraphs,
        slot: int,
        mark: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """AFD_ATTN_GRAPH_FULL: the graphed layer with its attention op in the
        graph, or None when this stage's micro-batch is not decode only."""
        from vllm.model_executor.layers.attention.attention import (
            get_attention_context,
        )

        attn_layer = self.self_attn.attn
        if not full.supported(attn_layer):
            return None
        attn_metadata, _, kv_cache, slot_mapping = get_attention_context(
            attn_layer.layer_name
        )
        inputs = full.inputs(attn_metadata, slot_mapping, int(hidden_states.shape[0]))
        if inputs is None:
            return None
        # The KV connector's layer hooks of the eager attention op, around
        # the replay.
        connector = kv_layer_connector(attn_metadata)
        if connector is not None:
            connector.wait_for_layer_load(attn_layer.layer_name)
        verifier = full.verifier
        if verifier is not None:
            eager = self._forward_eager_reference(
                slot, positions, hidden_states, residual
            )
            eager_kv = verifier.cache_entries(kv_cache, inputs[2])
        if mark is not None:
            mark(slot, 4)

        def layer_fn(*x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            q, k, v, res = self._graphed_pre_attention(x[0], x[1], x[2])
            attn_output = full.attention(
                attn_layer, kv_cache, attn_metadata, q, k, v, x[3], x[4], x[5]
            )
            return self._graphed_post_attention(attn_output, res)

        # The micro-batch's step: a forward context of its own, with the
        # metadata and the slots made for it.
        step = (
            (get_forward_context(), attn_metadata, slot_mapping)
            if ATTN_GRAPH_STEP_INPUTS
            else None
        )
        hidden_states, residual, topk_weights, topk_ids = full.graphs.run(
            self.layer_idx,
            slot,
            layer_fn,
            [hidden_states, residual, positions, *inputs],
            fills={SLOT_INPUT: -1},
            step=step,
            step_from=STEP_INPUTS_FROM,
        )
        if mark is not None:
            mark(slot, 5)
        if verifier is not None:
            verifier.check(
                self.layer_idx,
                slot,
                eager,
                (hidden_states, residual, topk_weights, topk_ids),
                eager_kv,
                verifier.cache_entries(kv_cache, inputs[2]),
            )
        if connector is not None:
            connector.save_kv_layer(attn_layer.layer_name, kv_cache, attn_metadata)
        mlp = self.mlp
        assert isinstance(mlp, AFDDeepseekV2RoutedAttentionMoE)
        if mlp.experts.delta is not None:
            mlp.experts.record_h_prime(residual)
        if mark is not None:
            mark(slot, 6)
        return mlp.forward_routed(hidden_states, topk_weights, topk_ids), residual

    def _forward_eager_reference(
        self,
        slot: int,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """AFD_ATTN_GRAPH_FULL_VERIFY: the outputs of the path without
        AFD_ATTN_GRAPH_FULL (the replays copy their inputs, which stay as they
        are), cloned."""
        graphs = self.attn_graphs
        assert graphs is not None
        pre, post = graphs
        q, k, v, res = pre.run(
            self.layer_idx,
            slot,
            self._graphed_pre_attention,
            [hidden_states, residual, positions],
        )
        attn_output = self.self_attn.attn(q, k, v)
        out = post.run(
            self.layer_idx,
            slot,
            self._graphed_post_attention,
            [attn_output, res],
        )
        return tuple(x.clone() for x in out)

    def _graphed_pre_attention(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        attn = self.self_attn
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
        qkv, _ = attn.qkv_proj(hidden_states)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q, k = attn.rotary_emb(positions, q, k)
        return q, k, v, residual

    def _graphed_post_attention(
        self,
        attn_output: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        hidden_states, _ = self.self_attn.o_proj(attn_output)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        mlp = self.mlp
        assert isinstance(mlp, AFDDeepseekV2RoutedAttentionMoE)
        router_logits, _ = mlp.gate(hidden_states)
        topk_weights, topk_ids = mlp.router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=torch.int32,
        )
        return hidden_states, residual, topk_weights, topk_ids

    def compute_attn_output(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if residual is None:
            residual = hidden_states.clone()
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        attn_kwargs: dict[str, torch.Tensor | None] = {
            "positions": positions,
            "hidden_states": hidden_states,
        }
        if not self.use_mha:
            attn_kwargs["llama_4_scaling"] = llama_4_scaling
        hidden_states = self.self_attn(**attn_kwargs)

        if (
            not isinstance(self.self_attn, native.DeepseekAttention)
            and hidden_states.dtype == torch.float16
        ):
            hidden_states *= 1.0 / self.routed_scaling_factor
            if self.layer_idx == 0:
                residual *= 1.0 / self.routed_scaling_factor

        hidden_states, residual = self.post_attention_layernorm(
            hidden_states,
            residual,
        )
        topk_weights = None
        topk_ids = None
        router_logits = None
        # NPU-only: Attention-side gate/topk is implemented in the NPU helper.
        if self.compute_gate_on_attention and self.is_moe_layer:
            from afd_plugin.model_executor.models.npu import (
                deepseek_v2_attention_gate,
            )

            topk_weights, topk_ids, router_logits = (
                deepseek_v2_attention_gate.compute_attention_gate_topk(
                    self,
                    hidden_states,
                )
            )
        return hidden_states, residual, topk_weights, topk_ids, router_logits

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        *,
        group_list: torch.Tensor | None = None,
        dynamic_scales: torch.Tensor | None = None,
        expand_x_shared: torch.Tensor | None = None,
        dynamic_scales_shared: torch.Tensor | None = None,
        topk_scales: torch.Tensor | None = None,
        group_list_type: int = 1,
        **kwargs: Any,
    ) -> torch.Tensor | AFDF2ATransferPayload:
        if self.compute_gate_on_attention and not self.is_moe_layer:
            raise RuntimeError(
                "Dense DeepSeek layers are computed on the Attention side "
                "when compute_gate_on_attention=true",
            )
        if (
            self.compute_gate_on_attention
            and native.current_platform.device_type == "npu"
        ):
            if group_list is None:
                raise RuntimeError(
                    "compute_gate_on_attention FFN MoE compute requires group_list",
                )
            # NPU-only: gated MoE FFN compute consumes Attention-side topk payloads.
            from afd_plugin.model_executor.models.npu import (
                deepseek_v2_attention_gate,
            )

            output = deepseek_v2_attention_gate.compute_attention_gate_moe_ffn(
                self,
                hidden_states=hidden_states,
                group_list=group_list,
                dynamic_scales=dynamic_scales,
                expand_x_shared=expand_x_shared,
                dynamic_scales_shared=dynamic_scales_shared,
                topk_scales=topk_scales,
                group_list_type=group_list_type,
            )
            return output
        if self.compute_gate_on_attention:
            raise RuntimeError(
                "GPU Attention-side gate must call compute_experts_output",
            )
        hidden_states = self.mlp(hidden_states)
        if (
            isinstance(self.mlp, native.DeepseekV2MLP)
            and hidden_states.dtype == torch.float16
        ):
            hidden_states *= 1.0 / self.routed_scaling_factor
        return hidden_states

    def compute_experts_output(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Execute the native external-router runner on the FFN role."""
        if not self.compute_gate_on_attention or not self.is_moe_layer:
            raise RuntimeError(
                "compute_experts_output requires an Attention-side-gate MoE layer",
            )
        if not isinstance(self.mlp, native.DeepseekV2MoE):
            raise RuntimeError("FFN role does not own a native DeepSeek MoE")
        if self.mlp.experts.is_internal_router:
            raise RuntimeError("FFN native runner must use external routing")
        return self.mlp.experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
        )

    def compute_routed_experts_output(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        a1q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the experts this FFN rank owns on the rows routed to it."""
        if not self.routed or not self.is_moe_layer:
            raise RuntimeError(
                "compute_routed_experts_output requires a routed MoE layer",
            )
        if not isinstance(self.mlp, AFDDeepseekV2RoutedFFNMoE):
            raise RuntimeError("FFN role does not own a routed DeepSeek MoE")
        return self.mlp.compute_routed_experts_output(
            hidden_states,
            topk_weights,
            topk_ids,
            a1q_scale=a1q_scale,
        )


@native.support_torch_compile
class AFDDeepseekV2Model(native.DeepseekV2Model):
    """DeepSeek model wrapper that routes Attention outputs through AFD."""

    fall_back_to_pt_during_load = False

    # Patch reason: native DeepSeek always creates native Decoder layers.
    # Patch functionality: create role-aware AFD layers without full allocation.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.26.0, vllm/model_executor/models/deepseek_v2.py
    # Commit: 568afb3a13806beb53bb2e6bd518269357b237c0
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # ### PATCH START: require AFD activation and avoid native allocation.
        afd_config = parse_afd_config(vllm_config, validate=False)
        if bool(
            getattr(
                vllm_config.parallel_config,
                "use_sequence_parallel_moe",
                False,
            ),
        ):
            raise RuntimeError(
                "AFD DeepSeek does not support sequence-parallel MoE",
            )
        torch.nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self.afd_config = afd_config
        # ### PATCH END

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.device = native.current_platform.device_type
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.is_v32 = hasattr(config, "index_topk")
        # ### PATCH START: allocate the Indexer buffer only on Attention.
        if self.is_v32 and afd_config.role == "attention":
            topk_tokens = config.index_topk
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                topk_tokens,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            topk_indices_buffer = None
        # ### PATCH END

        if native.get_pp_group().is_first_rank:
            self.embed_tokens = native.VocabParallelEmbedding(
                config.vocab_size,
                self.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = native.PPMissingLayer()

        # ### PATCH START: use the pinned role-aware DecoderLayer constructor.
        self.start_layer, self.end_layer, self.layers = native.make_layers(
            config.num_hidden_layers,
            lambda prefix: AFDDeepseekV2DecoderLayer(
                vllm_config=vllm_config,
                prefix=prefix,
                topk_indices_buffer=topk_indices_buffer,
            ),
            prefix=f"{prefix}.layers",
        )
        # Delta dispatch and combine compression (afd_plugin/delta_dispatch.py;
        # off by default).
        self.ffn_delta: FFNDeltaState | None = None
        delta, combine = delta_dispatch_configs(vllm_config)
        if delta.enabled:
            self._init_delta_dispatch(delta, vllm_config, afd_config, combine)
        if _ATTN_GRAPH and afd_config.role == "attention":
            self._init_attention_graphs(vllm_config)
        # ### PATCH END

        if native.get_pp_group().is_last_rank:
            self.norm = native.RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = native.PPMissingLayer()
        self.make_empty_intermediate_tensors = (
            native.make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"],
                self.hidden_size,
            )
        )
        self.aux_hidden_state_layers = tuple[int, ...]()

        # Needed by load_weights
        qk_nope_head_dim = getattr(config, "qk_nope_head_dim", 0)
        qk_rope_head_dim = getattr(config, "qk_rope_head_dim", 0)
        self.use_mha = config.model_type == "deepseek" or all(
            dim == 0 for dim in (qk_nope_head_dim, qk_rope_head_dim)
        )
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )

    def _init_attention_graphs(self, vllm_config: VllmConfig) -> None:
        """AFD_ATTN_GRAPH on the Attention role: one set of shared-expert
        graphs and one of pre/post-attention graphs for all the routed MoE
        layers. The layer graphs need the plain GQA attention
        (``DeepseekAttention``), no tensor or sequence parallelism, no delta
        dispatch (unless AFD_ATTN_GRAPH_DELTA), no routing replay and no fp16
        (whose overflow scaling the graphed layer leaves out)."""
        capture_stream = torch.cuda.Stream()
        shared_graphs = SegmentGraphs("shared_experts", capture_stream)
        verify = ATTN_GRAPH_FULL_VERIFY
        layer_graphs = (
            SegmentGraphs(
                "pre_attention",
                capture_stream,
                verifier=SegmentGraphVerifier(
                    "pre_attention", ("q", "k", "v", "residual")
                )
                if verify
                else None,
            ),
            SegmentGraphs(
                "post_attention",
                capture_stream,
                verifier=SegmentGraphVerifier(
                    "post_attention",
                    ("hidden_states", "residual", "topk_weights", "topk_ids"),
                )
                if verify
                else None,
            ),
        )
        full_graphs = (
            FullAttentionGraphs(capture_stream, vllm_config.model_config.max_model_len)
            if ATTN_GRAPH_FULL
            else None
        )
        num_shared = num_layer = 0
        for layer in self.layers:
            if not isinstance(layer, AFDDeepseekV2DecoderLayer):
                continue
            mlp = layer.mlp
            if not isinstance(mlp, AFDDeepseekV2RoutedAttentionMoE):
                continue
            if mlp.shared_experts is not None:
                mlp.shared_graphs = shared_graphs
                num_shared += 1
            # Layer 0 has no residual yet and runs natively.
            if (
                layer.layer_idx > 0
                and isinstance(layer.self_attn, native.DeepseekAttention)
                and mlp.tp_size == 1
                and not layer.use_sequence_parallel_moe
                and (mlp.experts.delta is None or _ATTN_GRAPH_DELTA)
                and not layer.p2p_delta
                and getattr(mlp.router, "_routing_replay_out", None) is None
                and vllm_config.model_config.dtype != torch.float16
            ):
                layer.attn_graphs = layer_graphs
                layer.attn_full_graphs = full_graphs
                num_layer += 1
        logger.info(
            "AFD attention CUDA graphs (AFD_ATTN_GRAPH): shared experts of %d "
            "layers, pre/post-attention pieces of %d layers, rows padded to "
            "multiples of %d; decode attention in the graphs "
            "(AFD_ATTN_GRAPH_FULL) %s; eager attention with one KV split "
            "(AFD_ATTN_FORCE_SPLITS) %s; the inputs a step's layers share copied "
            "once (AFD_ATTN_GRAPH_STEP_INPUTS) %s; replays checked against the "
            "eager path (AFD_ATTN_GRAPH_FULL_VERIFY) %s",
            num_shared,
            num_layer,
            GRAPH_ROW_STEP,
            "on" if full_graphs is not None else "off",
            "on" if ATTN_FORCE_SPLITS else "off",
            "on" if full_graphs is not None and ATTN_GRAPH_STEP_INPUTS else "off",
            "on" if verify else "off",
        )

    def _init_delta_dispatch(
        self,
        delta: DeltaDispatchConfig,
        vllm_config: VllmConfig,
        afd_config: AFDConfig,
        combine: CombineConfig | None = None,
    ) -> None:
        """Wire the delta dispatch states into the routed MoE layers.

        The Attention side shares one ``AttentionDeltaState`` between the
        layers' proxies, and each routed layer's ``post_attention_layernorm``
        becomes a ``ResidualRecordingRMSNorm`` (same normalization; it hands
        ``h'`` to the proxy). The FFN side keeps one ``FFNDeltaState`` used by
        ``compute_routed_experts_output``. Both list the same routed layers.
        """
        if not is_routed_afd(afd_config):
            raise ValueError("delta dispatch needs the routed connector")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("delta dispatch needs a bf16 model")
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("delta dispatch needs tensor parallel size 1")
        if not vllm_config.model_config.enforce_eager:
            raise ValueError("delta dispatch needs --enforce-eager")
        routed_cls = (
            AFDDeepseekV2RoutedAttentionMoE
            if afd_config.role == "attention"
            else AFDDeepseekV2RoutedFFNMoE
        )
        layers = [
            idx
            for idx in range(self.start_layer, self.end_layer)
            if isinstance(self.layers[idx].mlp, routed_cls)
        ]
        scale = getattr(self.config, "routed_scaling_factor", 1.0)
        max_tokens = int(vllm_config.scheduler_config.max_num_batched_tokens)
        # The formats the connector may switch between (level 0: delta /
        # combine).
        levels = format_levels_from_vllm_config(vllm_config)
        if afd_config.role == "attention":
            state = AttentionDeltaState(
                delta,
                layers,
                scale,
                num_ffn=int(afd_config.num_ffn_ranks),
                max_tokens=max_tokens,
                hidden=self.config.hidden_size,
                combine=combine,
                levels=levels,
            )
            for idx in layers:
                layer = self.layers[idx]
                proxy = layer.mlp.experts
                proxy.delta = state
                # Replaced before the weights are loaded (same parameters).
                layer.post_attention_layernorm = ResidualRecordingRMSNorm(
                    self.config.hidden_size,
                    eps=self.config.rms_norm_eps,
                    record=proxy.record_h_prime,
                )
        else:
            self.ffn_delta = FFNDeltaState(
                delta,
                layers,
                scale,
                hidden=self.hidden_size,
                num_attn=int(afd_config.num_attention_ranks),
                max_tokens=max_tokens,
                combine=combine,
                levels=levels,
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: native.IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | native.IntermediateTensors:
        if self.afd_config.connector == AFD_ASYNC_CONNECTOR:
            from afd_plugin.model_executor.models.npu import (
                deepseek_v2_async_cam_forward,
            )

            return deepseek_v2_async_cam_forward.run_model_forward(
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
            )
        return super().forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
        )

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        **kwargs: Any,
    ) -> torch.Tensor | AFDF2ATransferPayload:
        return self.layers[layer_idx].compute_ffn_output(
            hidden_states,
            **kwargs,
        )

    def compute_experts_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        return self.layers[layer_idx].compute_experts_output(
            hidden_states,
            router_logits,
        )

    def compute_routed_experts_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        a1q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer = self.layers[layer_idx]
        if self.ffn_delta is None:
            return layer.compute_routed_experts_output(
                hidden_states,
                topk_weights,
                topk_ids,
                a1q_scale=a1q_scale,
            )
        # Delta dispatch: rebuild every received row (h', or x for x_int4 / x_int8)
        # from the bytes and the words the connector handed over, normalize
        # h' here, then run the experts as for x rows; keep the partial sums.
        afd_metadata = get_afd_metadata_from_forward_context()
        if afd_metadata is None:
            raise RuntimeError("delta dispatch needs the stage of the received rows")
        stage = int(afd_metadata.stage_idx)
        norm = layer.post_attention_layernorm
        x = self.ffn_delta.decode(
            layer_idx,
            stage,
            hidden_states,
            lambda out, h: norm_from_residual(norm, out, h),
            out_rows=int(topk_ids.shape[0]),
            dtype=self.vllm_config.model_config.dtype,
        )
        output = layer.compute_routed_experts_output(
            x,
            topk_weights,
            topk_ids,
            a1q_scale=a1q_scale,
        )
        self.ffn_delta.after_experts(stage, output)
        return output

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx, layer in enumerate(self.layers)
            if isinstance(layer, AFDDeepseekV2DecoderLayer)
            and layer.uses_remote_experts
        )

    def get_experts_routing_spec(
        self,
        layer_idx: int,
    ) -> AFDExpertRoutingSpec:
        """Return the static native-router contract for graph capture."""
        layer = self.layers[layer_idx]
        gate = layer.mlp.gate
        return AFDExpertRoutingSpec(
            router_logits_width=int(layer.mlp.n_routed_experts),
            router_logits_dtype=gate.out_dtype or gate.weight.dtype,
        )

    def _get_llama_4_scaling(
        self,
        positions: torch.Tensor,
    ) -> torch.Tensor | None:
        llama_4_scaling_config = getattr(self.config, "llama_4_scaling", None)
        if llama_4_scaling_config is None:
            return None
        return native._get_llama_4_scaling(
            original_max_position_embeddings=llama_4_scaling_config[
                "original_max_position_embeddings"
            ],
            scaling_beta=llama_4_scaling_config["beta"],
            positions=positions,
        )


class AFDDeepseekV2ForCausalLM(native.DeepseekV2ForCausalLM):
    """DeepSeekV2 causal LM wrapper for AFD execution."""

    model_cls = AFDDeepseekV2Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        self.afd_config = parse_afd_config(vllm_config, validate=False)
        self.afd_role = self.afd_config.role
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        **kwargs: Any,
    ) -> torch.Tensor | AFDF2ATransferPayload:
        return self.model.compute_ffn_output(hidden_states, layer_idx, **kwargs)

    def compute_experts_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.compute_experts_output(
            hidden_states,
            layer_idx,
            router_logits,
        )

    def compute_routed_experts_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        a1q_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.compute_routed_experts_output(
            hidden_states,
            layer_idx,
            topk_weights,
            topk_ids,
            a1q_scale=a1q_scale,
        )

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return self.model.get_experts_layer_indices()

    def get_experts_routing_spec(
        self,
        layer_idx: int,
    ) -> AFDExpertRoutingSpec:
        return self.model.get_experts_routing_spec(layer_idx)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            _iter_role_weights(
                weights,
                role=self.afd_role,
                config=self.config,
                compute_gate_on_attention=self.afd_config.compute_gate_on_attention,
                routed=is_routed_afd(self.afd_config),
            )
        )


class AFDDeepseekForCausalLM(AFDDeepseekV2ForCausalLM):
    pass


class AFDDeepseekV3ForCausalLM(AFDDeepseekV2ForCausalLM):
    pass


class AFDGlmMoeDsaForCausalLM(AFDDeepseekV2ForCausalLM):
    pass


__all__ = [
    "AFDDeepseekForCausalLM",
    "AFDDeepseekV2ForCausalLM",
    "AFDDeepseekV3ForCausalLM",
    "AFDGlmMoeDsaForCausalLM",
]
