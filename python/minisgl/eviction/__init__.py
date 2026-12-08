from __future__ import annotations

from .base import EvictionPlan, LayerEvictionView
from .identity import IdentityEvictionPlan
from .r1kv import R1KVEvictionPlan
from .reversible_quant import Reversible3TierPlan
from .semfold import EpisodeFoldEvictionPlan
from .semseg import NativeSemSegEvictionPlan, SharedTokenEvictionPlan
from .snapkv import SnapKVEvictionPlan
from .stageq import StageQEvictionPlan, StageQSnapKVEvictionPlan
from .streamingllm import StreamingLLMEvictionPlan
from .triattention import TriAttentionEvictionPlan


def create_eviction_plan(name: str) -> EvictionPlan:
    """Build an eviction plan from a short ``"<method>[-<budget>]"`` string.

    ``<budget>`` is the number of KV tokens to keep (optional; a per-method default is used
    if omitted). Each method uses the paper's canonical configuration:

    - ``identity`` / ``none``      no compression (baseline)
    - ``agentkv-<budget>``         AgentKV: phase-aware Stage-Q with SnapKV scoring
    - ``rkv-<budget>``             R-KV: redundancy-aware eviction (faithful config)
    - ``streamingllm-<budget>``    StreamingLLM: attention sinks + recent window
    - ``triattn-<budget>``         TriAttention (needs calibration stats; see eviction/triattention_stats/README.md)
    """
    normalized = name.strip().lower()
    if normalized in {"", "identity", "none", "off"}:
        return IdentityEvictionPlan()

    method, _, budget_str = normalized.partition("-")
    budget = int(budget_str) if budget_str else None

    if method in {"agentkv", "stageq", "agentkv_sys"}:
        # AgentKV "Stage-Q q32 local strong": q32 / stages4 / obs8 / pool1 / sink16 / gqamean.
        # agentkv_sys adds identical system (<tools>) prefix protection for symmetric ablation.
        is_sys = method == "agentkv_sys"
        kwargs = dict(
            anchor_budget=32,
            num_stages=4,
            observation_window=8,
            pooling_kernel_size=1,
            sink_tokens=16,
            query_group_pooling="mean",
            protect_system=is_sys,
            requires_semantic_segments=is_sys,
        )
        if budget is not None:
            kwargs["budget"] = budget
        return StageQSnapKVEvictionPlan(name=normalized, **kwargs)

    if method in {
        "agentkv_stageqmax",
        "agentkv-stageqmax",
        "agentkv_stageqmax_pool7",
        "agentkv_sys_stageqmax",
    }:
        # A3 Symmetric Cross-Ablation: Per-Head AgentKV upgraded with StageQ-max 4-stage max
        # envelope + recent_tokens=128 (+ optional system prefix protection / pool7).
        is_sys = "sys" in method
        kwargs = dict(
            anchor_budget=32,
            num_stages=4,
            stage_fusion="max",
            observation_window=8,
            recent_tokens=128,
            pooling_kernel_size=7 if method.endswith("pool7") else 1,
            sink_tokens=16,
            query_group_pooling="mean",
            protect_system=is_sys,
            requires_semantic_segments=is_sys,
        )
        if budget is not None:
            kwargs["budget"] = budget
        return StageQSnapKVEvictionPlan(name=normalized, **kwargs)

    if method in {
        "page16_span_stageq",
        "page16_span_stageq_max",
        "page16_span_sys_stageq",
        "page16_span_sys_stageq_max",
        "page16_flat_stageq",
        "page16_flat_stageq_max",
        "page16_flat_sys_stageq",
        "page16_flat_sys_obs",
        "page16_flat_obs",
    }:
        # Gate 1A / 1B Whole-Page (16-token aligned) Zero-Copy Plans:
        # - page16_span[_sys]_stageq: Two-level Span-to-Page (StageQ-max + Turn span page cap +
        #   intra-span 16-token page top4_mean; zero 47D MLP, zero tau=1024, zero pool7).
        # - page16_flat[_sys]_stageq: Flat global 16-token page ranking with StageQ-max.
        # - page16_flat[_sys]_obs: Flat global 16-token page ranking with plain obs8 (no StageQ-max).
        is_span = method.startswith("page16_span_")
        protect_sys = "_sys_" in method
        use_stageq = "stageq" in method
        page_agg = "max" if method.endswith("_max") else "top4_mean"
        kwargs = dict(
            anchor_budget=32 if use_stageq else None,
            num_stages=4 if use_stageq else 1,
            stage_fusion="max" if use_stageq else "flat",
            observation_window=8,
            sink_tokens=16,
            recent_tokens=128,
            bimodal_container_tau=0,
            pool_kernel=1,
            history_grouping="turn" if is_span else "token",
            requires_semantic_segments=(is_span or protect_sys),
            page_block_size=16,
            page_mode="span" if is_span else "flat",
            page_agg=page_agg,
            span_cap_ratio=4,
            protect_system=protect_sys,
        )
        if budget is not None:
            kwargs["budget"] = budget
        return NativeSemSegEvictionPlan(name=normalized, **kwargs)

    if method in {"rkv", "r1kv"}:
        # Class defaults already encode the faithful R-KV config
        # (obs8 / pool7 / sink0 / gqamax / lambda0.07).
        kwargs = {"budget": budget} if budget is not None else {}
        return R1KVEvictionPlan(name=normalized, **kwargs)

    if method == "streamingllm":
        window = budget if budget is not None else 512
        return StreamingLLMEvictionPlan(name=normalized, sink_tokens=16, window_tokens=window)

    if method in {"triattn", "triattention"}:
        kwargs = {"budget": budget} if budget is not None else {}
        return TriAttentionEvictionPlan(name=normalized, **kwargs)

    if method in {"token", "token_shared"}:
        kwargs = {"budget": budget} if budget is not None else {}
        return SharedTokenEvictionPlan(name=normalized, **kwargs)

    if method in {"token_p16_pinned", "token-p16-pinned"}:
        kwargs = {"page_block_size": 16}
        if budget is not None:
            kwargs["budget"] = budget
        return SharedTokenEvictionPlan(name=normalized, **kwargs)

    if method in {"semseg", "native_mlp"}:
        kwargs = {"budget": budget} if budget is not None else {}
        return NativeSemSegEvictionPlan(name=normalized, **kwargs)

    if method in {"semseg_bimodal", "semseg-bimodal"}:
        import os

        tau = int(os.environ.get("MINISGL_CONTAINER_TAU", "1024") or 1024)
        kwargs = dict(bimodal_container_tau=tau, pool_kernel=7)
        if budget is not None:
            kwargs["budget"] = budget
        return NativeSemSegEvictionPlan(name=normalized, **kwargs)

    if method in {
        "semseg_bimodal_stageq",
        "semseg-bimodal-stageq",
        "token_bimodal_stageq",
        "turn_bimodal_stageq",
        "random_bimodal_stageq",
    }:
        import os

        tau = int(os.environ.get("MINISGL_CONTAINER_TAU", "1024") or 1024)
        grouping = "semseg_47d"
        if method.startswith("token_"):
            grouping = "token"
        elif method.startswith("turn_"):
            grouping = "turn"
        elif method.startswith("random_"):
            grouping = "random"
        kwargs = dict(
            anchor_budget=32,
            num_stages=4,
            stage_fusion="max",
            observation_window=8,
            sink_tokens=16,
            bimodal_container_tau=tau,
            pool_kernel=7,
            history_grouping=grouping,
        )
        if budget is not None:
            kwargs["budget"] = budget
        return NativeSemSegEvictionPlan(name=normalized, **kwargs)

    if method in {
        "semseg_stageq_qvar",
        "semseg-stageq-qvar",
        "token_stageq_qvar",
        "turn_stageq_qvar",
        "random_stageq_qvar",
    }:
        import os

        tau = int(os.environ.get("MINISGL_CONTAINER_TAU", "1024") or 1024)
        grouping = "semseg_47d"
        if method.startswith("token_"):
            grouping = "token"
        elif method.startswith("turn_"):
            grouping = "turn"
        elif method.startswith("random_"):
            grouping = "random"
        kwargs = dict(
            anchor_budget=32,
            num_stages=4,
            stage_fusion="max",
            observation_window=8,
            sink_tokens=16,
            recent_tokens=128,
            bimodal_container_tau=tau,
            pool_kernel=7,
            history_grouping=grouping,
            query_score_mode="qstd_hmax",
            layer_range_frac=(0.33, 0.85),
            score_k=8,
            ep_cap_ratio=0,
        )
        if budget is not None:
            kwargs["budget"] = budget
        return NativeSemSegEvictionPlan(name=normalized, **kwargs)

    if method in {
        "semseg_qvar",
        "semseg-qvar",
        "token_qvar",
        "turn_qvar",
        "random_qvar",
    }:
        import os

        tau = int(os.environ.get("MINISGL_CONTAINER_TAU", "1024") or 1024)
        grouping = "semseg_47d"
        if method.startswith("token_"):
            grouping = "token"
        elif method.startswith("turn_"):
            grouping = "turn"
        elif method.startswith("random_"):
            grouping = "random"
        kwargs = dict(
            observation_window=32,
            sink_tokens=16,
            recent_tokens=128,
            bimodal_container_tau=tau,
            pool_kernel=7,
            history_grouping=grouping,
            query_score_mode="qstd_hmax",
            layer_range_frac=(0.33, 0.85),
            score_k=8,
            ep_cap_ratio=4,
            ep_header=24,
        )
        if budget is not None:
            kwargs["budget"] = budget
        return NativeSemSegEvictionPlan(name=normalized, **kwargs)

    if method in {"semseg_stageq", "semseg-stageq"}:
        kwargs = dict(anchor_budget=32, num_stages=4, observation_window=8, sink_tokens=16)
        if budget is not None:
            kwargs["budget"] = budget
        return NativeSemSegEvictionPlan(name=normalized, **kwargs)

    if method in {
        "semfold",
        "semfold_cent",
        "semfold-cent",
        "random_fold",
        "random-fold",
        "fixed512_fold",
        "fixed512-fold",
    }:
        norm_m = method.replace("-", "_")
        if norm_m == "semfold":
            grouping = "semseg_47d"
        elif norm_m == "semfold_cent":
            grouping = "semseg_centered"
        elif norm_m == "random_fold":
            grouping = "random"
        else:
            grouping = "fixed_512"
        kwargs = dict(history_grouping=grouping)
        if budget is not None:
            kwargs["budget"] = budget
        return EpisodeFoldEvictionPlan(name=normalized, **kwargs)

    if method in {
        "semseg_rev3tier",
        "semseg-rev3tier",
        "semseg_demoteonly",
        "semseg-demoteonly",
        "random_demoteonly",
        "random-demoteonly",
        "fixed256_demoteonly",
        "fixed256-demoteonly",
        "semseg_2pool",
        "semseg-2pool",
        "random_2pool",
        "random-2pool",
        "fixed256_2pool",
        "fixed256-2pool",
        "fixed256_rev3tier",
        "fixed256-rev3tier",
        "random_rev3tier",
        "random-rev3tier",
        "kivi4_only",
        "kivi4-only",
    }:
        import os

        tau = int(os.environ.get("MINISGL_CONTAINER_TAU", "1024") or 1024)
        norm_m = method.replace("-", "_")
        if norm_m == "semseg_rev3tier":
            kwargs = dict(history_grouping="semseg_47d", bimodal_container_tau=tau, allow_promote=True, kivi4_only=False, two_pool_bf16_int4=False)
        elif norm_m == "semseg_demoteonly":
            kwargs = dict(history_grouping="semseg_47d", bimodal_container_tau=tau, allow_promote=False, kivi4_only=False, two_pool_bf16_int4=False)
        elif norm_m == "random_demoteonly":
            kwargs = dict(history_grouping="random", bimodal_container_tau=tau, allow_promote=False, kivi4_only=False, two_pool_bf16_int4=False)
        elif norm_m == "fixed256_demoteonly":
            kwargs = dict(history_grouping="fixed_256", bimodal_container_tau=0, allow_promote=False, kivi4_only=False, two_pool_bf16_int4=False)
        elif norm_m == "semseg_2pool":
            kwargs = dict(history_grouping="semseg_47d", bimodal_container_tau=tau, allow_promote=False, kivi4_only=False, two_pool_bf16_int4=True)
        elif norm_m == "random_2pool":
            kwargs = dict(history_grouping="random", bimodal_container_tau=tau, allow_promote=False, kivi4_only=False, two_pool_bf16_int4=True)
        elif norm_m == "fixed256_2pool":
            kwargs = dict(history_grouping="fixed_256", bimodal_container_tau=0, allow_promote=False, kivi4_only=False, two_pool_bf16_int4=True)
        elif norm_m == "fixed256_rev3tier":
            kwargs = dict(history_grouping="fixed_256", bimodal_container_tau=0, allow_promote=True, kivi4_only=False, two_pool_bf16_int4=False)
        elif norm_m == "random_rev3tier":
            kwargs = dict(history_grouping="random", bimodal_container_tau=tau, allow_promote=True, kivi4_only=False, two_pool_bf16_int4=False)
        else:  # kivi4_only
            kwargs = dict(history_grouping="fixed_256", bimodal_container_tau=0, allow_promote=False, kivi4_only=True, two_pool_bf16_int4=False)
        if budget is not None:
            kwargs["budget"] = budget
        return Reversible3TierPlan(name=normalized, **kwargs)

    raise ValueError(
        f"Unknown eviction plan: {name!r}. Expected one of "
        "identity / agentkv-<budget> / rkv-<budget> / streamingllm-<budget> / triattn-<budget>."
    )


from .manager import EvictionManager


__all__ = [
    "EpisodeFoldEvictionPlan",
    "EvictionManager",
    "EvictionPlan",
    "LayerEvictionView",
    "IdentityEvictionPlan",
    "NativeSemSegEvictionPlan",
    "R1KVEvictionPlan",
    "Reversible3TierPlan",
    "SharedTokenEvictionPlan",
    "SnapKVEvictionPlan",
    "StageQEvictionPlan",
    "StageQSnapKVEvictionPlan",
    "StreamingLLMEvictionPlan",
    "TriAttentionEvictionPlan",
    "create_eviction_plan",
]
