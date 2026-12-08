"""Shared-index token & 47D Native Semantic-Segment eviction plans for Mini-SGLang.

All plans in this module set ``shared_index_across_layers_heads = True``, enabling
Mini-SGLang's EvictionManager to reuse existing physical KV slots via page-table
re-indexing (zero KV-tensor copy) when ``page_size == 1`` and ``MINISGL_ZERO_KV_COPY != "0"``.

Fairness alignment with official Mini-SGLang plans (AgentKV / R-KV / StreamingLLM):
  - ``budget`` denotes the exact TOTAL physical KV token budget retained after compaction
    (matching ``agentkv-<budget>`` and ``rkv-<budget>``), plus optional explicit prefix pinning
    only when configured uniformly via ``MINISGL_PIN_PREFIX_TOKENS``.
  - ``token-<budget>`` (SharedTokenEvictionPlan): shares the exact same attention scoring
    and zero-KV-copy path as ``semseg-<budget>``, isolating the pure effect of semantic
    segment boundaries.
  - ``semseg-<budget>`` (NativeSemSegEvictionPlan): uses our frozen 47D NativeHiddenSegmenter
    (5,313 params, zero CPU Embedding) + proportional Top-20% segment scoring + single-slot
    boundary trimming (matching our frozen pg0 champion).
  - ``semseg_stageq-<budget>`` (NativeSemSegStageQEvictionPlan): orthogonal combination of
    47D semantic segment boundaries with AgentKV's 4-stage Query Ring (q32 / 4x8).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from minisgl.eviction.base import (
    LayerEvictionView,
    SelectionProfile,
    profile_add,
    profile_end_cuda,
    profile_start_cuda,
)

# Import frozen 47D NativeHiddenSegmenter from parent research workspace
_KV_SEG_ROOT = Path(
    os.environ.get("KV_SEG_ROOT", str(Path(__file__).resolve().parents[6]))
)
if str(_KV_SEG_ROOT) not in sys.path:
    sys.path.insert(0, str(_KV_SEG_ROOT))

DEFAULT_47D_CKPT = Path(
    os.environ.get(
        "SEMSEG_47D_CKPT",
        str(_KV_SEG_ROOT / "runs/step2_native_mlp/invariant_mlp_v3_47d_qwen3_8b.pt"),
    )
)

# Qwen3 chat template special token IDs for message boundary parsing
QWEN3_IM_START_ID = 151644
QWEN3_IM_END_ID = 151645
QWEN3_TOOL_RESP_ID = 151665
QWEN3_THINK_START_ID = 151667
QWEN3_THINK_END_ID = 151668
QWEN3_ROLE_SYSTEM_ID = 8948
QWEN3_ROLE_USER_ID = 872
QWEN3_ROLE_ASSISTANT_ID = 77091
QWEN3_ROLE_TOOL_ID = 14172
UNASSIGNED_SEM_UNIT_ID = -2
CONTAINER_SEM_UNIT_ID = -3


def _score_q_against_k_cand(
    q_obs: torch.Tensor,
    k_cand: torch.Tensor,
    num_kv_heads: int,
    query_group_pooling: str,
    query_score_mode: str = "mean",
) -> torch.Tensor:
    q_len, num_q_heads, head_dim = q_obs.shape
    group_size = num_q_heads // num_kv_heads
    # [O, H_kv, G, D] -> [H_kv, O*G, D] @ [H_kv, D, C] -> [H_kv, O, G, C]
    q_mat = (
        q_obs.reshape(q_len, num_kv_heads, group_size, head_dim)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, q_len * group_size, head_dim)
    )
    logits = (
        torch.matmul(q_mat, k_cand.transpose(1, 2))
        .reshape(num_kv_heads, q_len, group_size, k_cand.shape[1])
        .mul_(1.0 / math.sqrt(head_dim))
    )
    if query_score_mode == "qstd_hmax" and q_len >= 2:
        # Query-Variance Sink Cancellation: unconditional massive-activation sinks have
        # constant attention across Q (Std_q ~= 0), whereas query-specific retrieval needles
        # spike on matching query tokens (high Std_q). Taking max over all H_q heads
        # preserves sparse retrieval-head peaks without dilution by non-retrieval heads.
        probs = torch.softmax(logits, dim=-1).float()  # [H_kv, O, G, C]
        return probs.std(dim=1).amax(dim=(0, 1))
    if query_group_pooling == "max":
        return torch.softmax(logits.max(dim=2).values, dim=-1).mean(dim=(0, 1)).float()
    return torch.softmax(logits, dim=-1).mean(dim=(0, 1, 2)).float()


def _compute_layer_shared_scores(
    view: LayerEvictionView,
    candidate_indices: torch.Tensor,
    anchor_budget: int | None = None,
    query_group_pooling: str = "mean",
    stage_fusion: str = "flat",
    query_score_mode: str = "mean",
) -> torch.Tensor | None:
    """Compute per-candidate shared attention score averaged across KV heads for one layer."""
    if view.k is None:
        return None
    if stage_fusion == "max" and view.q_observation_by_stage:
        non_empty = [q_stage for q_stage in view.q_observation_by_stage if q_stage.numel() > 0]
        if not non_empty:
            return None
        tok = profile_start_cuda(view.profile, "semseg_score_gpu_ms", view.device)
        k_cand = view.k[candidate_indices].permute(1, 0, 2)  # [H_kv, C, D]
        q_cat = non_empty[0] if len(non_empty) == 1 else torch.cat(non_empty, dim=0)  # [Q_tot, H_q, D]
        q_tot, num_q_heads, head_dim = q_cat.shape
        group_size = num_q_heads // view.num_kv_heads
        q_mat = (
            q_cat.reshape(q_tot, view.num_kv_heads, group_size, head_dim)
            .permute(1, 0, 2, 3)
            .reshape(view.num_kv_heads, q_tot * group_size, head_dim)
        )
        logits = (
            torch.matmul(q_mat, k_cand.transpose(1, 2))
            .reshape(view.num_kv_heads, q_tot, group_size, k_cand.shape[1])
            .mul_(1.0 / math.sqrt(head_dim))
        )
        if query_score_mode == "qstd_hmax":
            probs_full = torch.softmax(logits, dim=-1).float()  # [H_kv, Q_tot, G, C]
            if len(non_empty) == 1:
                best_scores = (
                    probs_full.std(dim=1).amax(dim=(0, 1))
                    if q_tot >= 2
                    else probs_full.mean(dim=1).amax(dim=(0, 1))
                )
            else:
                stage_lens = [int(q.shape[0]) for q in non_empty]
                if len(set(stage_lens)) == 1 and stage_lens[0] >= 2:
                    # [H_kv, S, Q_s, G, C] -> std over Q_s -> max over H_kv, S, G -> [C]
                    best_scores = (
                        probs_full.view(
                            view.num_kv_heads, len(non_empty), stage_lens[0], group_size, -1
                        )
                        .std(dim=2)
                        .amax(dim=(0, 1, 2))
                    )
                else:
                    stage_scores = []
                    for p in torch.split(probs_full, stage_lens, dim=1):
                        if p.shape[1] >= 2:
                            stage_scores.append(p.std(dim=1).amax(dim=(0, 1)))
                        else:
                            stage_scores.append(p.mean(dim=1).amax(dim=(0, 1)))
                    best_scores = torch.stack(stage_scores, dim=0).max(dim=0).values
            profile_end_cuda(tok)
            return best_scores

        if query_group_pooling == "max":
            probs = torch.softmax(logits.max(dim=2).values, dim=-1).mean(dim=0).float()  # [Q_tot, C]
        else:
            probs = torch.softmax(logits, dim=-1).mean(dim=(0, 2)).float()  # [Q_tot, C]
        if len(non_empty) == 1:
            best_scores = probs.mean(dim=0)
        else:
            stage_lens = [int(q.shape[0]) for q in non_empty]
            if len(set(stage_lens)) == 1:
                best_scores = (
                    probs.view(len(non_empty), stage_lens[0], -1).mean(dim=1).max(dim=0).values
                )
            else:
                stage_means = [p.mean(dim=0) for p in torch.split(probs, stage_lens, dim=0)]
                best_scores = torch.stack(stage_means, dim=0).max(dim=0).values
        profile_end_cuda(tok)
        return best_scores

    if view.q_observation is None or view.q_observation.numel() == 0:
        return None
    q_obs = view.q_observation
    if anchor_budget is not None and q_obs.shape[0] > anchor_budget:
        q_obs = q_obs[:anchor_budget]

    tok = profile_start_cuda(view.profile, "semseg_score_gpu_ms", view.device)
    k_cand = view.k[candidate_indices].permute(1, 0, 2)  # [H_kv, C, D]
    scores = _score_q_against_k_cand(
        q_obs, k_cand, view.num_kv_heads, query_group_pooling, query_score_mode=query_score_mode
    )
    profile_end_cuda(tok)
    return scores


def _mandatory_indices(
    physical_cached_len: int,
    sink_tokens: int,
    recent_tokens: int,
    pin_prefix_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    prefix_keep = min(physical_cached_len, max(sink_tokens, pin_prefix_tokens))
    if prefix_keep > 0:
        parts.append(torch.arange(prefix_keep, dtype=torch.long, device=device))
    rec_start = max(prefix_keep, physical_cached_len - max(0, recent_tokens))
    if rec_start < physical_cached_len:
        parts.append(torch.arange(rec_start, physical_cached_len, dtype=torch.long, device=device))
    if not parts:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.unique_consecutive(torch.cat(parts))


def _candidate_indices(physical_cached_len: int, mandatory: torch.Tensor, device: torch.device) -> torch.Tensor:
    mask = torch.ones(physical_cached_len, dtype=torch.bool, device=device)
    if mandatory.numel() > 0:
        mask[mandatory] = False
    return torch.nonzero(mask, as_tuple=False).squeeze(-1)


def _aggregate_span_topk20(scores_cand: torch.Tensor, local_pos: torch.Tensor) -> float:
    """Proportional Top-20% quantile-aligned density score (exact match to HF v3 champion)."""
    vals = scores_cand[local_pos]
    n = int(vals.numel())
    if n == 0:
        return 0.0
    k = max(1, (n + 4) // 5)  # ceil(0.20 * n)
    if k >= n:
        return float(vals.mean().item())
    return float(torch.topk(vals, k=k, largest=True).values.mean().item())


def _aggregate_page_scores(
    page_tok_scores: torch.Tensor,
    page_agg: str = "top4_mean",
) -> torch.Tensor:
    """Aggregate [num_pages, page_size] token scores into [num_pages] page scores."""
    eff_agg = (os.environ.get("MINISGL_PAGE16_AGG") or page_agg).strip().lower()
    p_sz = int(page_tok_scores.shape[1])
    if eff_agg == "max":
        return page_tok_scores.max(dim=1).values
    if eff_agg == "mean":
        return page_tok_scores.mean(dim=1)
    if eff_agg == "top2_mean":
        k = min(p_sz, 2)
        return torch.topk(page_tok_scores, k=k, dim=1, largest=True).values.mean(dim=1)
    # Default: top4_mean (top-25% within a 16-token page; quantile-aligned & anti-dilution)
    k = min(p_sz, max(1, p_sz // 4))
    return torch.topk(page_tok_scores, k=k, dim=1, largest=True).values.mean(dim=1)


def select_page_aligned_keep_1d(
    physical_cached_len: int,
    budget: int,
    page_size: int,
    sink_pages: int,
    recent_full_pages: int,
    cand_page_scores: torch.Tensor,
    cand_tok_scores: torch.Tensor,
    sem_unit_ids: torch.Tensor | None,
    page_mode: str = "span",
    span_cap_ratio: int = 4,
    protect_system: bool = False,
) -> torch.Tensor:
    """Select whole ``page_size``-aligned physical pages (plus mandatory partial tail page).

    Guarantees:
      1. Every retained non-tail token belongs to a COMPLETE ``page_size``-token physical page
         ``[p * page_size, (p + 1) * page_size)`` (zero intra-page holes).
      2. If ``physical_cached_len % page_size > 0``, the trailing partial page is always kept
         intact at the very end so subsequent decode writes fill it seamlessly.
      3. Total occupied physical pages ``<= budget // page_size`` and retained tokens ``<= budget``.
    """
    device = cand_page_scores.device
    P = int(page_size)
    L = int(physical_cached_len)
    budget_pages = max(1, int(budget) // P)
    num_full = L // P
    tail_len = L % P
    total_pages = num_full + (1 if tail_len > 0 else 0)
    if L <= budget or total_pages <= budget_pages:
        return torch.arange(L, dtype=torch.long, device=device)

    cand_start_pg = min(sink_pages, num_full)
    cand_end_pg = max(cand_start_pg, num_full - recent_full_pages)
    num_cand_pages = cand_end_pg - cand_start_pg
    mandatory_pages = cand_start_pg + (num_full - cand_end_pg) + (1 if tail_len > 0 else 0)
    keep_cand_pages = max(0, budget_pages - mandatory_pages)

    if num_cand_pages <= 0 or keep_cand_pages >= num_cand_pages:
        return torch.arange(L, dtype=torch.long, device=device)

    def _materialize_pages(chosen_cand_rel: list[int] | np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(chosen_cand_rel, torch.Tensor):
            rel_t = chosen_cand_rel.to(device=device, dtype=torch.long)
        else:
            rel_t = torch.as_tensor(chosen_cand_rel, dtype=torch.long, device=device)
        full_pg_parts: list[torch.Tensor] = []
        if cand_start_pg > 0:
            full_pg_parts.append(torch.arange(0, cand_start_pg, dtype=torch.long, device=device))
        if rel_t.numel() > 0:
            full_pg_parts.append(torch.sort(rel_t).values + cand_start_pg)
        if cand_end_pg < num_full:
            full_pg_parts.append(torch.arange(cand_end_pg, num_full, dtype=torch.long, device=device))
        kept_full_pgs = (
            torch.cat(full_pg_parts)
            if full_pg_parts
            else torch.empty(0, dtype=torch.long, device=device)
        )
        offsets = torch.arange(P, dtype=torch.long, device=device)
        parts: list[torch.Tensor] = []
        if kept_full_pgs.numel() > 0:
            parts.append((kept_full_pgs.unsqueeze(1) * P + offsets.unsqueeze(0)).reshape(-1))
        if tail_len > 0:
            parts.append(torch.arange(num_full * P, L, dtype=torch.long, device=device))
        if not parts:
            return torch.empty(0, dtype=torch.long, device=device)
        return torch.cat(parts)

    if keep_cand_pages == 0:
        return _materialize_pages([])

    protect_sys = protect_system or (os.environ.get("MINISGL_PAGE16_PROTECT_SYS", "0") == "1")
    min_hist_pages = max(0, int(os.environ.get("MINISGL_PAGE16_MIN_HIST_PAGES", "16") or 16))

    if page_mode != "span" or sem_unit_ids is None or sem_unit_ids.numel() < cand_end_pg * P:
        if protect_sys and sem_unit_ids is not None and sem_unit_ids.numel() >= cand_end_pg * P:
            # Fair flat control with identical system (<tools>) prefix protection:
            # protect system pages first (up to keep_cand_pages - min_hist_pages), then
            # rank all non-system history pages flatly by page score.
            pg_scores_np = cand_page_scores.detach().float().cpu().numpy()
            uids_np = (
                sem_unit_ids[cand_start_pg * P : cand_end_pg * P]
                .detach()
                .cpu()
                .numpy()
                .reshape(num_cand_pages, P)
            )
            sys_mask = (uids_np == -1).sum(axis=1) >= (P // 2)
            sys_rel = np.flatnonzero(sys_mask)
            hist_rel = np.flatnonzero(~sys_mask)
            keep_pg_mask = np.zeros(num_cand_pages, dtype=np.bool_)
            rem_keep = keep_cand_pages
            sys_cap = min(int(sys_rel.size), max(1, keep_cand_pages - min_hist_pages))
            if sys_cap > 0 and rem_keep > 0:
                alloc_sys = min(sys_cap, rem_keep)
                if alloc_sys >= sys_rel.size:
                    keep_pg_mask[sys_rel] = True
                else:
                    s_vals = pg_scores_np[sys_rel]
                    top_s = np.argpartition(s_vals, s_vals.size - alloc_sys)[s_vals.size - alloc_sys :]
                    keep_pg_mask[sys_rel[top_s]] = True
                rem_keep -= alloc_sys
            if rem_keep > 0 and hist_rel.size > 0:
                if rem_keep >= hist_rel.size:
                    keep_pg_mask[hist_rel] = True
                    rem_keep -= int(hist_rel.size)
                else:
                    h_vals = pg_scores_np[hist_rel]
                    top_h = np.argpartition(h_vals, h_vals.size - rem_keep)[h_vals.size - rem_keep :]
                    keep_pg_mask[hist_rel[top_h]] = True
                    rem_keep = 0
            if rem_keep > 0:
                leftover = np.flatnonzero(~keep_pg_mask)
                if leftover.size > 0:
                    if rem_keep >= leftover.size:
                        keep_pg_mask[leftover] = True
                    else:
                        l_vals = pg_scores_np[leftover]
                        top_l = np.argpartition(l_vals, l_vals.size - rem_keep)[l_vals.size - rem_keep :]
                        keep_pg_mask[leftover[top_l]] = True
            return _materialize_pages(np.flatnonzero(keep_pg_mask))
        top_rel = torch.topk(cand_page_scores, k=keep_cand_pages, largest=True, sorted=False).indices
        return _materialize_pages(top_rel)

    # Two-level Span-to-Page bounded whole-page allocation (zero magic-number tau/pool7):
    # 1. Assign each candidate 16-token page uniquely to ONE span uid (majority vote;
    #    tie-break by uid of highest-scoring token in the page).
    # 2. Cap each non-system span's Pass-1 claim at `span_cap_pages = keep_cand_pages // ratio`.
    # 3. Score each span by proportional Top-20% of its `min(m, unit_cap)` best pages.
    # 4. Pass 1: winning spans claim up to `unit_cap` highest-scoring whole pages.
    # 5. Pass 2: greedily fill any remaining page budget from leftover pages of capped spans.
    pg_scores_np = cand_page_scores.detach().float().cpu().numpy()  # [num_cand_pages]
    tok_scores_np = cand_tok_scores.detach().float().cpu().numpy().reshape(num_cand_pages, P)
    uids_np = (
        sem_unit_ids[cand_start_pg * P : cand_end_pg * P]
        .detach()
        .cpu()
        .numpy()
        .reshape(num_cand_pages, P)
    )

    groups: dict[int, list[int]] = {}
    for p_rel in range(num_cand_pages):
        row_u = uids_np[p_rel]
        first_u = int(row_u[0])
        if np.all(row_u == first_u):
            owner_uid = first_u
        else:
            uniq_u, counts = np.unique(row_u, return_counts=True)
            max_cnt = int(counts.max())
            tied = uniq_u[counts == max_cnt]
            if tied.size == 1:
                owner_uid = int(tied[0])
            else:
                row_s = tok_scores_np[p_rel]
                best_u = int(tied[0])
                best_s = -1e30
                for cand_u in tied:
                    sc_u = float(row_s[row_u == cand_u].max())
                    if sc_u > best_s:
                        best_s = sc_u
                        best_u = int(cand_u)
                owner_uid = best_u
        groups.setdefault(owner_uid, []).append(p_rel)

    eff_cap_ratio = int(os.environ.get("MINISGL_PAGE16_CAP_RATIO", str(span_cap_ratio)) or span_cap_ratio)
    span_cap_pages = max(4, keep_cand_pages // max(1, eff_cap_ratio))
    hdr_pages = max(0, int(os.environ.get("MINISGL_PAGE16_HDR_PAGES", "0") or 0))

    # Build ranked span entries: (priority_tier, span_score, uid_int, pg_rel_array)
    span_entries: list[tuple[int, float, int, np.ndarray]] = []
    for uid_int, rel_list in groups.items():
        grp_np = np.asarray(rel_list, dtype=np.int64)
        vals = pg_scores_np[grp_np]
        m = int(vals.size)
        if uid_int == -1:
            unit_cap = min(m, max(1, keep_cand_pages - min_hist_pages)) if protect_sys else m
        else:
            unit_cap = span_cap_pages
        eff_m = min(m, unit_cap)
        k = max(1, (eff_m + 4) // 5)  # ceil(0.20 * min(m, unit_cap))
        if k >= m:
            sc = float(vals.mean())
        else:
            sc = float(np.partition(vals, m - k)[m - k :].mean())
        prio = 1 if (protect_sys and uid_int == -1) else 0
        span_entries.append((prio, sc, uid_int, grp_np))

    span_entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
    keep_pg_mask = np.zeros(num_cand_pages, dtype=np.bool_)
    rem_keep = keep_cand_pages
    leftover_pools: list[np.ndarray] = []

    for _prio, _sc, uid_int, grp_np in span_entries:
        if rem_keep <= 0:
            break
        m = int(grp_np.size)
        if uid_int == -1:
            unit_cap = min(m, max(1, keep_cand_pages - min_hist_pages)) if protect_sys else m
        else:
            unit_cap = span_cap_pages
        alloc = min(m, unit_cap, rem_keep)
        if alloc >= m:
            keep_pg_mask[grp_np] = True
        else:
            hdr = min(hdr_pages, max(0, alloc // 4))
            chosen_mask = np.zeros(m, dtype=np.bool_)
            if hdr > 0:
                chosen_mask[:hdr] = True
            body_need = alloc - hdr
            if body_need > 0:
                body_vals = pg_scores_np[grp_np[hdr:]]
                if body_need >= body_vals.size:
                    chosen_mask[hdr:] = True
                else:
                    top_body = np.argpartition(body_vals, body_vals.size - body_need)[
                        body_vals.size - body_need :
                    ]
                    chosen_mask[hdr + top_body] = True
            keep_pg_mask[grp_np[chosen_mask]] = True
            leftover_pools.append(grp_np[~chosen_mask])
        rem_keep -= alloc

    if rem_keep > 0 and leftover_pools:
        rem_idx = np.concatenate(leftover_pools)
        if rem_keep >= rem_idx.size:
            keep_pg_mask[rem_idx] = True
        else:
            rem_vals = pg_scores_np[rem_idx]
            top_rem = np.argpartition(rem_vals, rem_vals.size - rem_keep)[
                rem_vals.size - rem_keep :
            ]
            keep_pg_mask[rem_idx[top_rem]] = True

    chosen_rel = np.flatnonzero(keep_pg_mask)
    return _materialize_pages(chosen_rel)


def select_semantic_keep_1d(
    physical_cached_len: int,
    cand_indices: torch.Tensor,
    cand_scores: torch.Tensor,
    mandatory: torch.Tensor,
    budget: int,
    sem_unit_ids: torch.Tensor | None,
    bimodal: bool = False,
    pool_kernel: int = 1,
    score_k: int = 0,
    ep_cap_ratio: int = 0,
    ep_header: int = 24,
) -> torch.Tensor:
    """Select exact ``budget`` shared token indices using proportional Top-20% segment eviction.

    When ``bimodal=True`` (Container-Aware Bimodal Eviction):
      1. Applies unified ``max_pool1d(kernel_size=pool_kernel)`` across the ENTIRE physical
         score sequence BEFORE comparing heterogeneous containers vs normal semantic segments
         (eliminating pooling scale bias).
      2. Single heterogeneous container messages (system ``<tools>`` or single mega-tool
         payloads with ``L_msg > tau``, stamped ``CONTAINER_SEM_UNIT_ID = -3``) compete as
         fine-grained pooled tokens on the exact same scale as normal multi-turn semantic
         segments (``uid >= 0``, scored by Top-20% pooled density).
    """
    device = cand_indices.device
    if physical_cached_len <= budget or cand_indices.numel() == 0:
        return torch.arange(physical_cached_len, dtype=torch.long, device=device)

    keep_cand_budget = max(0, budget - int(mandatory.numel()))
    drop_budget = max(0, int(cand_indices.numel()) - keep_cand_budget)
    if drop_budget <= 0:
        return torch.arange(physical_cached_len, dtype=torch.long, device=device)

    eff_scores = cand_scores
    if pool_kernel > 1 and cand_indices.numel() > 0:
        # Pool uniformly across contiguous physical positions so adjacent entity tokens
        # share the exact same scale across BOTH container tokens and normal semantic segments.
        full_scores = torch.zeros(physical_cached_len, dtype=torch.float32, device=device)
        full_scores[cand_indices] = cand_scores.float()
        pad = pool_kernel // 2
        pooled_full = torch.nn.functional.max_pool1d(
            full_scores.view(1, 1, -1), kernel_size=pool_kernel, stride=1, padding=pad
        ).view(-1)
        eff_scores = pooled_full[cand_indices]

    if sem_unit_ids is None or sem_unit_ids.numel() < physical_cached_len:
        keep_local = torch.topk(eff_scores, k=keep_cand_budget, largest=True, sorted=False).indices
        selected = cand_indices[keep_local]
        return torch.sort(torch.cat([mandatory, selected])).values

    # Single D2H copy of 1D candidate scores (~20 KB) eliminates 50-150 per-segment GPU syncs!
    cand_cpu_np = cand_indices.detach().cpu().numpy()
    scores_np = eff_scores.detach().float().cpu().numpy()
    cand_uids_np = sem_unit_ids[:physical_cached_len].numpy()[cand_cpu_np]

    groups: dict[int, list[int]] = {}
    container_locals: list[int] = []
    if bimodal:
        is_cont = cand_uids_np == CONTAINER_SEM_UNIT_ID
        if is_cont.any():
            container_locals = np.flatnonzero(is_cont).tolist()
        non_cont_pos = np.flatnonzero(~is_cont)
        for local_i in non_cont_pos.tolist():
            uid_int = int(cand_uids_np[local_i])
            groups.setdefault(uid_int, []).append(local_i)
    else:
        for local_i, uid_int in enumerate(cand_uids_np.tolist()):
            groups.setdefault(uid_int, []).append(local_i)

    eff_score_k = int(os.environ.get("MINISGL_SEMSEG_SCORE_K", str(score_k)) or 0)
    ep_cap_env = os.environ.get("MINISGL_SEMSEG_EPISODE_CAP")
    if ep_cap_env is not None and ep_cap_env != "":
        ep_cap_raw = int(ep_cap_env)
        ep_cap = max(64, keep_cand_budget // 4) if ep_cap_raw < 0 else ep_cap_raw
    elif ep_cap_ratio > 0:
        ep_cap = max(64, keep_cand_budget // ep_cap_ratio)
    else:
        ep_cap = 0
    eff_ep_header = int(os.environ.get("MINISGL_SEMSEG_EP_HEADER", str(ep_header)) or 0)

    # Unified unit entries: (score_float, is_single_token, uid_int, payload)
    entries: list[tuple[float, bool, int, Any]] = []
    if container_locals:
        for loc_i in container_locals:
            entries.append((float(scores_np[loc_i]), True, CONTAINER_SEM_UNIT_ID, loc_i))

    for uid_int, idxs in groups.items():
        grp_np = np.asarray(idxs, dtype=np.int64)
        vals = scores_np[grp_np]
        n = vals.size
        k = min(n, eff_score_k) if eff_score_k > 0 else max(1, (n + 4) // 5)
        if k >= n:
            sc = float(vals.mean())
        else:
            # Exact Top-k mean in O(n) via np.partition (no full sort)
            sc = float(np.partition(vals, n - k)[n - k :].mean())
        entries.append((sc, False, uid_int, grp_np))

    if ep_cap > 0:
        # Hierarchical Macro-to-Micro Semantic-Episode Selection:
        # 1. Rank episodes & containers highest-to-lowest by length-debiased score.
        # 2. Winning non-system episodes claim up to `ep_cap` tokens (system uid==-1 exempt from ep_cap).
        # 3. Remaining budget (if any after 1st pass) is filled greedily from the best
        #    remaining tokens inside already-selected winning episodes.
        entries.sort(key=lambda item: item[0], reverse=True)
        keep_cand_mask_np = np.zeros(scores_np.shape[0], dtype=np.bool_)
        rem_keep = keep_cand_budget
        leftover_pools: list[np.ndarray] = []
        for _sc, is_single, uid_int, payload in entries:
            if rem_keep <= 0:
                break
            if is_single:
                keep_cand_mask_np[payload] = True
                rem_keep -= 1
            else:
                grp_np = payload
                g_len = int(grp_np.size)
                unit_cap = g_len if uid_int == -1 else ep_cap
                alloc = min(g_len, unit_cap, rem_keep)
                if alloc >= g_len:
                    keep_cand_mask_np[grp_np] = True
                else:
                    hdr = min(eff_ep_header, max(0, alloc // 4))
                    chosen_mask = np.zeros(g_len, dtype=np.bool_)
                    if hdr > 0:
                        chosen_mask[:hdr] = True
                    body_need = alloc - hdr
                    if body_need > 0:
                        body_vals = scores_np[grp_np[hdr:]]
                        if body_need >= body_vals.size:
                            chosen_mask[hdr:] = True
                        else:
                            top_body = np.argpartition(body_vals, body_vals.size - body_need)[
                                body_vals.size - body_need :
                            ]
                            chosen_mask[hdr + top_body] = True
                    keep_cand_mask_np[grp_np[chosen_mask]] = True
                    leftover_pools.append(grp_np[~chosen_mask])
                rem_keep -= alloc
        if rem_keep > 0 and leftover_pools:
            rem_idx = np.concatenate(leftover_pools)
            if rem_keep >= rem_idx.size:
                keep_cand_mask_np[rem_idx] = True
            else:
                rem_vals = scores_np[rem_idx]
                top_rem = np.argpartition(rem_vals, rem_vals.size - rem_keep)[
                    rem_vals.size - rem_keep :
                ]
                keep_cand_mask_np[rem_idx[top_rem]] = True
        keep_cand_mask = torch.from_numpy(keep_cand_mask_np).to(device=device)
        selected = cand_indices[keep_cand_mask]
        return torch.sort(torch.cat([mandatory, selected])).values

    entries.sort(key=lambda item: item[0])

    keep_cand_mask_np = np.ones(scores_np.shape[0], dtype=np.bool_)
    rem_drop = drop_budget
    for _sc, is_single, _uid_int, payload in entries:
        if rem_drop <= 0:
            break
        if is_single:
            keep_cand_mask_np[payload] = False
            rem_drop -= 1
        else:
            grp_np = payload
            g_len = int(grp_np.size)
            if g_len <= rem_drop:
                keep_cand_mask_np[grp_np] = False
                rem_drop -= g_len
            else:
                # Boundary trim: drop the exact `rem_drop` lowest-scoring tokens in this segment
                vals = scores_np[grp_np]
                drop_part = np.argpartition(vals, rem_drop - 1)[:rem_drop]
                keep_cand_mask_np[grp_np[drop_part]] = False
                rem_drop = 0

    keep_cand_mask = torch.from_numpy(keep_cand_mask_np).to(device=device)
    selected = cand_indices[keep_cand_mask]
    return torch.sort(torch.cat([mandatory, selected])).values


class SessionSemSegTracker:
    """Per-session online 47D NativeHiddenSegmenter tracking Qwen3 message boundaries.

    Parses ``<|im_start|>{role}...<|im_end|>`` spans directly from token IDs and consumes
    3-depth ``{0.50, 0.67, 0.75}`` hidden vectors captured during the real Qwen3 forward pass.
    """

    def __init__(
        self,
        ckpt_path: Path | str = DEFAULT_47D_CKPT,
        bimodal_container_tau: int = 0,
        history_grouping: str = "semseg_47d",
        session_seed: int = 42,
        random_cut_prob: float = 0.25,
    ) -> None:
        self.history_grouping: str = str(history_grouping)
        self.session_seed: int = int(session_seed)
        self.random_cut_prob: float = float(random_cut_prob)
        self._rng = np.random.default_rng(self.session_seed)
        if self.history_grouping == "semseg_47d":
            from native_segmenter import NativeHiddenSegmenter

            self.segmenter = NativeHiddenSegmenter(mode="native_mlp", ckpt_path=Path(ckpt_path))
        else:
            self.segmenter = None
        self.bimodal_container_tau: int = int(bimodal_container_tau)
        self.cur_seg_id: int = 0
        self.system_end_pos: int = 0
        self.initialized: bool = False
        self._pending_role: str | None = None
        self._pending_sum: np.ndarray | None = None  # [3, H] float32
        self._pending_cnt: int = 0
        self.total_seg_ms: float = 0.0
        self.num_steps: int = 0
        # Zero-training online anisotropy-centered boundary state (`semseg_centered`)
        self._cent_mu: list[np.ndarray | None] = []
        self._cent_hist: list[list[np.ndarray]] = []
        self._cent_surp: list[float] = []
        self._cent_since_cut: int = 0

    def reset(self) -> None:
        if self.segmenter is not None:
            self.segmenter.reset()
        self._rng = np.random.default_rng(self.session_seed)
        self.cur_seg_id = 0
        self.system_end_pos = 0
        self.initialized = False
        self._pending_role = None
        self._pending_sum = None
        self._pending_cnt = 0
        self.total_seg_ms = 0.0
        self.num_steps = 0
        self._cent_mu = []
        self._cent_hist = []
        self._cent_surp = []
        self._cent_since_cut = 0

    @staticmethod
    def _mean_to_norm_vecs(sum_arr: np.ndarray, cnt: int) -> list[np.ndarray]:
        denom = float(max(1, cnt))
        vecs: list[np.ndarray] = []
        for d in range(sum_arr.shape[0]):
            v = (sum_arr[d] / denom).astype(np.float32, copy=False)
            n = float(np.linalg.norm(v))
            vecs.append((v / n).astype(np.float32) if n > 1e-12 else np.zeros_like(v))
        return vecs

    def ingest_hidden_span(
        self,
        token_count: int,
        depth_hidden_vecs: list[np.ndarray],
        role: str,
    ) -> int:
        """Feed one completed message's mean-pooled 3-depth hidden vectors into 47D MLP."""
        if role == "system":
            return -1
        import json
        import time

        t0 = time.perf_counter()
        if self.history_grouping == "token":
            self.num_steps += 1
            self.initialized = True
            return CONTAINER_SEM_UNIT_ID
        if self.history_grouping == "turn":
            # Atomic ReAct turn/step grouping (StepKV-style): user starts new unit,
            # assistant starts new unit, tool attaches to preceding assistant unit.
            cut = self.initialized and (role in ("user", "assistant"))
            if cut:
                self.cur_seg_id += 1
            dec = {"cut": cut, "probability": 1.0 if cut else 0.0}
        elif self.history_grouping == "random":
            # Matched-granularity random boundary control.
            p = float(self._rng.random()) if self.initialized else 1.0
            cut = self.initialized and (p < self.random_cut_prob)
            if cut:
                self.cur_seg_id += 1
            dec = {"cut": cut, "probability": p}
        elif self.history_grouping == "fixed_512":
            # Fixed logical blocks are computed deterministically from retained_positions in SemFold.
            dec = {"cut": False, "probability": 0.0}
        elif self.history_grouping == "semseg_centered":
            # Zero-training online anisotropy-centered multi-depth cosine surprise.
            # Removes the narrow hidden-state cone mean before measuring local shift (W=4),
            # with a 2-message peak debounce to suppress lag+1 double cuts.
            n_d = len(depth_hidden_vecs)
            if not self._cent_mu:
                self._cent_mu = [None] * n_d
                self._cent_hist = [[] for _ in range(n_d)]
            step_n = self.num_steps
            surp_sum = 0.0
            valid_d = 0
            for d in range(n_d):
                v = depth_hidden_vecs[d]
                mu = self._cent_mu[d]
                hist_d = self._cent_hist[d]
                if hist_d and mu is not None:
                    # Shrinkage cone centering (0.85 * lagged running mean) removes the static
                    # anisotropic cone without collapsing the initial episode's residuals to noise.
                    mu_shift = 0.85 * mu
                    prev_w = hist_d[-4:]
                    vc = v - mu_shift
                    vn = float(np.linalg.norm(vc))
                    cc = np.mean(np.stack(prev_w, axis=0), axis=0) - mu_shift
                    cn = float(np.linalg.norm(cc))
                    if vn > 1e-8 and cn > 1e-8:
                        surp_sum += max(0.0, 1.0 - float(np.dot(vc / vn, cc / cn)))
                        valid_d += 1
                mu_new = v.copy() if mu is None else ((mu * float(step_n) + v) / float(step_n + 1))
                self._cent_mu[d] = mu_new
                hist_d.append(v.copy())
                if len(hist_d) > 8:
                    hist_d.pop(0)
            s_cur = (surp_sum / float(valid_d)) if valid_d > 0 else 0.0
            cut = False
            prob = 0.0
            if self.initialized:
                self._cent_since_cut += 1
                if len(self._cent_surp) >= 3:
                    arr = np.asarray(self._cent_surp, dtype=np.float32)
                    med = float(np.median(arr))
                    mad = float(np.median(np.abs(arr - med)))
                    scale = max(0.04, 1.4826 * mad)
                    z = (s_cur - med) / scale
                    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z - 1.2))))
                    if z >= 1.25 and self._cent_since_cut >= 2 and role != "tool":
                        cut = True
                        self.cur_seg_id += 1
                        self._cent_since_cut = 0
                self._cent_surp.append(s_cur)
            dec = {"cut": cut, "probability": prob}
        else:
            assert self.segmenter is not None
            dec = self.segmenter.step(depth_hidden_vecs, role, max(1, int(token_count)))
            if dec["cut"] and self.initialized:
                self.cur_seg_id += 1
        self.total_seg_ms += (time.perf_counter() - t0) * 1000.0
        self.num_steps += 1
        self.initialized = True
        dbg_path = os.environ.get("MINISGL_SEMSEG_DEBUG_JSONL")
        if dbg_path:
            rec = {
                "step": self.num_steps,
                "role": role,
                "token_count": int(token_count),
                "cut": bool(dec.get("cut", False)),
                "prob": float(dec.get("probability", dec.get("prob", 0.0))),
                "seg_id": int(self.cur_seg_id),
            }
            p = Path(dbg_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return self.cur_seg_id

    def ingest_prefill_spans(
        self,
        sem_unit_ids: torch.Tensor,
        spans_meta: list[tuple[str, int, int, bool, int]],
        span_sums_cpu: torch.Tensor | None,
    ) -> None:
        """Update ``sem_unit_ids`` in-place from a prefill chunk's message spans."""
        needs_hidden = self.history_grouping in {"semseg_47d", "semseg_centered"}
        sums_np = (
            span_sums_cpu.numpy()
            if (span_sums_cpu is not None and span_sums_cpu.numel() > 0)
            else None
        )
        for idx, (role, phys_start, phys_end, is_complete, tok_cnt) in enumerate(spans_meta):
            if tok_cnt <= 0:
                continue
            if needs_hidden and sums_np is None:
                continue
            cur_sum = sums_np[idx] if sums_np is not None else None  # [3, H] float32 or None
            has_pending = self._pending_cnt > 0
            if role == "continuation" and not has_pending and tok_cnt <= 4:
                # Trailing closing tag / newline (e.g. `<|im_end|>\n`) after a max_tokens-capped decode
                if phys_end > phys_start:
                    sem_unit_ids[phys_start:phys_end] = self.cur_seg_id
                continue
            if has_pending and (role == "continuation" or role == self._pending_role):
                use_role = self._pending_role or "assistant"
                total_sum = (
                    (self._pending_sum + cur_sum)
                    if (self._pending_sum is not None and cur_sum is not None)
                    else cur_sum
                )
                total_cnt = self._pending_cnt + tok_cnt
            else:
                use_role = "assistant" if role == "continuation" else role
                total_sum = cur_sum
                total_cnt = tok_cnt

            if is_complete:
                vecs = (
                    self._mean_to_norm_vecs(total_sum, total_cnt)
                    if (needs_hidden and total_sum is not None)
                    else []
                )
                seg_id = self.ingest_hidden_span(total_cnt, vecs, use_role)
                # Container-Aware Bimodal Guardrail #1: trigger STRICTLY on single non-system
                # oversized data messages (L_msg > tau), NEVER on cumulative segment length and
                # NEVER on system <tools> (which must stay atomic as executable tool schemas!).
                stamp_id = (
                    CONTAINER_SEM_UNIT_ID
                    if (
                        self.bimodal_container_tau > 0
                        and use_role != "system"
                        and total_cnt > self.bimodal_container_tau
                    )
                    else seg_id
                )
                if has_pending:
                    unassigned = sem_unit_ids == UNASSIGNED_SEM_UNIT_ID
                    if unassigned.any():
                        sem_unit_ids[unassigned] = stamp_id
                if phys_end > phys_start:
                    sem_unit_ids[phys_start:phys_end] = stamp_id
                self._pending_role = None
                self._pending_sum = None
                self._pending_cnt = 0
            else:
                self._pending_role = use_role
                self._pending_sum = total_sum.copy() if total_sum is not None else None
                self._pending_cnt = total_cnt
                if phys_end > phys_start:
                    sem_unit_ids[phys_start:phys_end] = UNASSIGNED_SEM_UNIT_ID

    def finalize_decode_message(
        self,
        sem_unit_ids: torch.Tensor,
        decode_sum: np.ndarray | None,
        decode_cnt: int,
    ) -> int | None:
        """Finalize an assistant decode turn (or flush pending decode before compaction)."""
        needs_hidden = self.history_grouping in {"semseg_47d", "semseg_centered"}
        total_sum = self._pending_sum
        total_cnt = self._pending_cnt
        use_role = self._pending_role or "assistant"
        if decode_cnt > 0:
            if decode_sum is not None:
                total_sum = decode_sum if total_sum is None else (total_sum + decode_sum)
            total_cnt += int(decode_cnt)
        if total_cnt <= 0:
            return None
        if needs_hidden and total_sum is None:
            return None
        vecs = (
            self._mean_to_norm_vecs(total_sum, total_cnt)
            if (needs_hidden and total_sum is not None)
            else []
        )
        seg_id = self.ingest_hidden_span(total_cnt, vecs, use_role)
        unassigned = sem_unit_ids == UNASSIGNED_SEM_UNIT_ID
        if unassigned.any():
            sem_unit_ids[unassigned] = seg_id
        self._pending_role = None
        self._pending_sum = None
        self._pending_cnt = 0
        return seg_id

    @staticmethod
    def split_qwen3_messages(
        token_ids: list[int],
        tokenizer: Any | None = None,
    ) -> list[tuple[str, int, int, bool]]:
        """Split a Qwen3 token sequence into [(role, start_idx, end_idx, is_complete), ...]."""
        spans: list[tuple[str, int, int, bool]] = []
        n = len(token_ids)
        i = 0
        while i < n:
            if token_ids[i] == QWEN3_IM_START_ID:
                end = i + 1
                while end < n and token_ids[end] != QWEN3_IM_END_ID:
                    end += 1
                is_complete = end < n
                if is_complete:
                    end += 1  # include <|im_end|>
                    if end < n and token_ids[end] == 198:
                        end += 1  # include trailing newline '\n' matching ChatML message span
                role = "user"
                if i + 1 < end:
                    rid = token_ids[i + 1]
                    if rid == QWEN3_ROLE_SYSTEM_ID:
                        role = "system"
                    elif rid == QWEN3_ROLE_ASSISTANT_ID:
                        role = "assistant"
                    elif rid == QWEN3_ROLE_TOOL_ID:
                        role = "tool"
                    elif rid == QWEN3_ROLE_USER_ID:
                        preview = token_ids[i + 2 : min(end, i + 12)]
                        role = "tool" if QWEN3_TOOL_RESP_ID in preview else "user"
                    elif tokenizer is not None:
                        header = tokenizer.decode(
                            token_ids[i + 1 : min(end, i + 4)], skip_special_tokens=False
                        ).strip()
                        first_line = header.splitlines()[0].strip().lower() if header else ""
                        if first_line.startswith("system"):
                            role = "system"
                        elif first_line.startswith("assistant"):
                            role = "assistant"
                        elif first_line.startswith("tool"):
                            role = "tool"
                        elif first_line.startswith("user"):
                            body_preview = tokenizer.decode(
                                token_ids[i + 1 : min(end, i + 12)], skip_special_tokens=False
                            )
                            role = "tool" if "<tool_response>" in body_preview else "user"
                spans.append((role, i, end, is_complete))
                i = end
            else:
                start = i
                while i < n and token_ids[i] != QWEN3_IM_START_ID and token_ids[i] != QWEN3_IM_END_ID:
                    i += 1
                is_complete = i < n and token_ids[i] == QWEN3_IM_END_ID
                if is_complete:
                    i += 1
                    if i < n and token_ids[i] == 198:
                        i += 1
                spans.append(("continuation", start, i, is_complete))
        return spans


@dataclass(frozen=True)
class SharedTokenEvictionPlan:
    """Shared-index attention-based token eviction (fair zero-KV-copy token baseline)."""

    name: str = "token"
    budget: int = 1024
    sink_tokens: int = 16
    observation_window: int = 8
    recent_tokens: int = 128
    query_group_pooling: str = "mean"
    page_block_size: int = 1
    requires_page_size_one: bool = True
    requires_logical_positions: bool = False
    requires_kv_view: bool = True
    requires_v_view: bool = False
    requires_query_observation: bool = True
    requires_kv_phase_ids: bool = False
    shared_index_across_layers_heads: bool = True
    uses_shared_layer_aggregation: bool = True

    def select_layer(self, view: LayerEvictionView) -> torch.Tensor:
        keep = torch.arange(view.physical_cached_len, dtype=torch.long, device=view.device)
        return keep.unsqueeze(0).expand(view.num_kv_heads, -1)

    def select_shared_streaming(
        self,
        physical_cached_len: int,
        device: torch.device,
        views_iter: Any,
        sem_unit_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        L = physical_cached_len
        if L <= self.budget:
            return torch.arange(L, dtype=torch.long, device=device)
        pin_prefix = int(os.environ.get("MINISGL_PIN_PREFIX_TOKENS", "0") or 0)
        mandatory = _mandatory_indices(L, self.sink_tokens, self.recent_tokens, pin_prefix, device)
        if mandatory.numel() >= self.budget:
            return mandatory[: self.budget]
        cand = _candidate_indices(L, mandatory, device)
        if cand.numel() == 0:
            return mandatory

        acc_scores: torch.Tensor | None = None
        valid_layers = 0
        for v in views_iter:
            s = _compute_layer_shared_scores(v, cand, query_group_pooling=self.query_group_pooling)
            if s is not None:
                acc_scores = s if acc_scores is None else (acc_scores + s)
                valid_layers += 1
        if acc_scores is None or valid_layers == 0:
            return torch.arange(L, dtype=torch.long, device=device)
        cand_scores = acc_scores / valid_layers
        keep_cand_k = min(self.budget - int(mandatory.numel()), int(cand.numel()))
        keep_local = torch.topk(cand_scores, k=keep_cand_k, largest=True, sorted=False).indices
        keep_toks = torch.sort(torch.cat([mandatory, cand[keep_local]])).values
        if self.page_block_size > 1:
            P = int(self.page_block_size)
            num_full = L // P
            tail_len = L % P
            full_toks = keep_toks[keep_toks < num_full * P]
            pinned_full_pgs = (
                torch.unique(torch.div(full_toks, P, rounding_mode="floor"))
                if full_toks.numel() > 0
                else torch.empty(0, dtype=torch.long, device=device)
            )
            offsets = torch.arange(P, dtype=torch.long, device=device)
            parts: list[torch.Tensor] = []
            if pinned_full_pgs.numel() > 0:
                parts.append((pinned_full_pgs.unsqueeze(1) * P + offsets.unsqueeze(0)).reshape(-1))
            if tail_len > 0:
                parts.append(torch.arange(num_full * P, L, dtype=torch.long, device=device))
            return torch.cat(parts) if parts else torch.empty(0, dtype=torch.long, device=device)
        return keep_toks

    def select_shared_from_views(
        self,
        views: list[LayerEvictionView],
        sem_unit_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v0 = views[0]
        return self.select_shared_streaming(
            physical_cached_len=v0.physical_cached_len,
            device=v0.device,
            views_iter=views,
            sem_unit_ids=sem_unit_ids,
        )


@dataclass(frozen=True)
class NativeSemSegEvictionPlan:
    """Our frozen 47D Native Semantic-Segment eviction plan (zero-KV-copy in Mini-SGLang)."""

    name: str = "semseg"
    budget: int = 1024
    sink_tokens: int = 16
    observation_window: int = 8
    recent_tokens: int = 128
    query_group_pooling: str = "mean"
    anchor_budget: int | None = None
    num_stages: int = 1
    stage_fusion: str = "flat"
    bimodal_container_tau: int = 0
    pool_kernel: int = 1
    history_grouping: str = "semseg_47d"
    query_score_mode: str = "mean"
    layer_range_frac: tuple[float, float] = (0.0, 1.0)
    score_k: int = 0
    ep_cap_ratio: int = 0
    ep_header: int = 24
    page_block_size: int = 1
    page_mode: str = "none"
    page_agg: str = "top4_mean"
    span_cap_ratio: int = 4
    protect_system: bool = False
    requires_page_size_one: bool = True
    requires_logical_positions: bool = False
    requires_kv_view: bool = True
    requires_v_view: bool = False
    requires_query_observation: bool = True
    requires_kv_phase_ids: bool = False
    requires_semantic_segments: bool = True
    shared_index_across_layers_heads: bool = True
    uses_shared_layer_aggregation: bool = True

    @property
    def requires_hidden_states(self) -> bool:
        return self.requires_semantic_segments and self.history_grouping in {
            "semseg_47d",
            "semseg_centered",
        }

    @property
    def requires_per_stage_queries(self) -> bool:
        return self.stage_fusion == "max" and self.num_stages > 1

    @property
    def query_ring_capacity(self) -> int:
        if self.anchor_budget is not None and self.num_stages > 0:
            return self.anchor_budget // self.num_stages
        return self.observation_window

    @property
    def query_ring_num_stages(self) -> int:
        return self.num_stages

    def select_layer(self, view: LayerEvictionView) -> torch.Tensor:
        keep = torch.arange(view.physical_cached_len, dtype=torch.long, device=view.device)
        return keep.unsqueeze(0).expand(view.num_kv_heads, -1)

    def select_shared_streaming(
        self,
        physical_cached_len: int,
        device: torch.device,
        views_iter: Any,
        sem_unit_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        L = physical_cached_len
        if L <= self.budget:
            return torch.arange(L, dtype=torch.long, device=device)
        pin_prefix = int(os.environ.get("MINISGL_PIN_PREFIX_TOKENS", "0") or 0)

        if self.page_block_size > 1:
            P = int(self.page_block_size)
            budget_pages = max(1, int(self.budget) // P)
            num_full = L // P
            tail_len = L % P
            total_pages = num_full + (1 if tail_len > 0 else 0)
            if total_pages <= budget_pages:
                return torch.arange(L, dtype=torch.long, device=device)
            prefix_toks = max(self.sink_tokens, pin_prefix)
            sink_pages = (prefix_toks + P - 1) // P if prefix_toks > 0 else 0
            recent_rem = max(0, self.recent_tokens - tail_len)
            recent_full_pages = (recent_rem + P - 1) // P if recent_rem > 0 else 0
            cand_start_pg = min(sink_pages, num_full)
            cand_end_pg = max(cand_start_pg, num_full - recent_full_pages)
            num_cand_pages = cand_end_pg - cand_start_pg
            mandatory_pages = cand_start_pg + (num_full - cand_end_pg) + (1 if tail_len > 0 else 0)
            if num_cand_pages <= 0 or mandatory_pages >= budget_pages:
                return select_page_aligned_keep_1d(
                    physical_cached_len=L,
                    budget=self.budget,
                    page_size=P,
                    sink_pages=sink_pages,
                    recent_full_pages=recent_full_pages,
                    cand_page_scores=torch.empty(0, dtype=torch.float32, device=device),
                    cand_tok_scores=torch.empty(0, dtype=torch.float32, device=device),
                    sem_unit_ids=sem_unit_ids,
                    page_mode=self.page_mode,
                    span_cap_ratio=self.span_cap_ratio,
                    protect_system=self.protect_system,
                )
            cand = torch.arange(cand_start_pg * P, cand_end_pg * P, dtype=torch.long, device=device)
            acc_scores: torch.Tensor | None = None
            valid_layers = 0
            for v in views_iter:
                s = _compute_layer_shared_scores(
                    v,
                    cand,
                    anchor_budget=self.anchor_budget,
                    query_group_pooling=self.query_group_pooling,
                    stage_fusion=self.stage_fusion,
                    query_score_mode=self.query_score_mode,
                )
                if s is not None:
                    acc_scores = s if acc_scores is None else (acc_scores + s)
                    valid_layers += 1
            if acc_scores is None or valid_layers == 0:
                return torch.arange(L, dtype=torch.long, device=device)
            cand_tok_scores = acc_scores / valid_layers
            eff_pool_k = int(os.environ.get("MINISGL_PAGE16_POOL_K", str(self.pool_kernel)) or 1)
            if eff_pool_k > 1 and cand_tok_scores.numel() > 0:
                cand_tok_scores = torch.nn.functional.max_pool1d(
                    cand_tok_scores.float().view(1, 1, -1),
                    kernel_size=eff_pool_k,
                    stride=1,
                    padding=eff_pool_k // 2,
                ).view(-1)
            cand_page_scores = _aggregate_page_scores(
                cand_tok_scores.view(num_cand_pages, P), page_agg=self.page_agg
            )
            return select_page_aligned_keep_1d(
                physical_cached_len=L,
                budget=self.budget,
                page_size=P,
                sink_pages=sink_pages,
                recent_full_pages=recent_full_pages,
                cand_page_scores=cand_page_scores,
                cand_tok_scores=cand_tok_scores,
                sem_unit_ids=sem_unit_ids,
                page_mode=self.page_mode,
                span_cap_ratio=self.span_cap_ratio,
                protect_system=self.protect_system,
            )

        mandatory = _mandatory_indices(L, self.sink_tokens, self.recent_tokens, pin_prefix, device)
        if mandatory.numel() >= self.budget:
            return mandatory[: self.budget]
        cand = _candidate_indices(L, mandatory, device)
        if cand.numel() == 0:
            return mandatory

        acc_scores = None
        valid_layers = 0
        for v in views_iter:
            s = _compute_layer_shared_scores(
                v,
                cand,
                anchor_budget=self.anchor_budget,
                query_group_pooling=self.query_group_pooling,
                stage_fusion=self.stage_fusion,
                query_score_mode=self.query_score_mode,
            )
            if s is not None:
                acc_scores = s if acc_scores is None else (acc_scores + s)
                valid_layers += 1
        if acc_scores is None or valid_layers == 0:
            return torch.arange(L, dtype=torch.long, device=device)
        cand_scores = acc_scores / valid_layers
        return select_semantic_keep_1d(
            physical_cached_len=L,
            cand_indices=cand,
            cand_scores=cand_scores,
            mandatory=mandatory,
            budget=self.budget,
            sem_unit_ids=sem_unit_ids,
            bimodal=(self.bimodal_container_tau > 0),
            pool_kernel=self.pool_kernel,
            score_k=self.score_k,
            ep_cap_ratio=self.ep_cap_ratio,
            ep_header=self.ep_header,
        )

    def select_shared_from_views(
        self,
        views: list[LayerEvictionView],
        sem_unit_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v0 = views[0]
        return self.select_shared_streaming(
            physical_cached_len=v0.physical_cached_len,
            device=v0.device,
            views_iter=views,
            sem_unit_ids=sem_unit_ids,
        )
