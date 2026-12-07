"""Improvement C: 3-Tier Reversible Mixed-Precision KV Cache (BF16 / INT8 / INT4 + Hard Evict).

Implements strict byte-matched GPU KV precision allocation + KIVI/DynamicKV-faithful
per-channel Key / per-token Value group-wise fake quantization + CPU backup restoration
inside Mini-SGLang (`page_size == 1`), enabling controlled head-to-head comparison of:
  - ``semseg_rev3tier-<B>``   : 47D semantic boundaries + bimodal + StageQ + 3-tier reversible
  - ``semseg_demoteonly-<B>`` : 47D irreversible ablation (demotion allowed, promotion blocked)
  - ``fixed256_rev3tier-<B>`` : DynamicKV-style logical 256-token fixed storage blocks + reversible
  - ``random_rev3tier-<B>``   : Matched-rate random segment boundaries + StageQ + 3-tier reversible
  - ``kivi4_only-<B>``        : KIVI-4 baseline (uniform INT4 + forced hard eviction if overflow)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from minisgl.eviction.base import LayerEvictionView
from minisgl.eviction.semseg import (
    CONTAINER_SEM_UNIT_ID,
    _candidate_indices,
    _compute_layer_shared_scores,
    _mandatory_indices,
)

# Tier encodings (stored as int8 per slot/token)
TIER_EVICT: int = -1
TIER_INT4: int = 0
TIER_INT8: int = 1
TIER_BF16: int = 2

# Honest per-token BF16-equivalent GPU memory costs (includes FP16 min & scale per 32-elem group):
# - BF16: 16.0 bits/elem => 1.00000
# - INT8:  8.0 bits + 32/32 = 9.0 bits/elem => 0.56250
# - INT4:  4.0 bits + 32/32 = 5.0 bits/elem => 0.31250
COST_BF16: float = 1.0
COST_INT8: float = 0.5625
COST_INT4: float = 0.3125
UPGRADE_COST_4_TO_8: float = COST_INT8 - COST_INT4  # 0.25


def _quantize_chunk_minmax(chunk: torch.Tensor, bits: int, reduce_dim: int) -> torch.Tensor:
    qmax = float((1 << bits) - 1)
    c_f = chunk.float()
    c_min = c_f.amin(dim=reduce_dim, keepdim=True)
    c_max = c_f.amax(dim=reduce_dim, keepdim=True)
    scale = (c_max - c_min).clamp(min=1e-6) / qmax
    q = torch.round((c_f - c_min) / scale).clamp(0.0, qmax)
    return (q * scale + c_min).to(dtype=chunk.dtype)


def fake_quant_k_per_channel(k: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Per-channel asymmetric group-wise fake quantization on K ``[L, H_kv, D]``.

    Quantizes along token dimension ``dim=0`` in groups of ``group_size=32``.
    Tail remainders shorter than 8 tokens are merged into the preceding group so
    K is never quantized with artificially tiny groups that would yield near-zero error.
    """
    L = int(k.shape[0])
    if L == 0:
        return k
    if L <= group_size:
        return _quantize_chunk_minmax(k, bits=bits, reduce_dim=0)

    bounds: list[tuple[int, int]] = []
    pos = 0
    while pos < L:
        end = min(L, pos + group_size)
        if L - end > 0 and (L - end) < 8:
            # Merge short remainder into current chunk so last chunk length in [32, 39]
            end = L
        bounds.append((pos, end))
        pos = end

    out = torch.empty_like(k)
    for s, e in bounds:
        out[s:e] = _quantize_chunk_minmax(k[s:e], bits=bits, reduce_dim=0)
    return out


def fake_quant_v_per_token(v: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Per-token asymmetric group-wise fake quantization on V ``[L, H_kv, D]``."""
    L, H_kv, D = v.shape
    if L == 0:
        return v
    if D % group_size == 0:
        g_cnt = D // group_size
        v_g = v.reshape(L, H_kv, g_cnt, group_size)
        return _quantize_chunk_minmax(v_g, bits=bits, reduce_dim=-1).reshape(L, H_kv, D)
    return _quantize_chunk_minmax(v, bits=bits, reduce_dim=-1)


def fake_quant_kv_by_units(
    k: torch.Tensor,
    v: torch.Tensor,
    unit_ids_np: np.ndarray,
    bits: int,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake-quantize K (per-channel within contiguous units / 32-tok pools) and V (per-token)."""
    L = int(k.shape[0])
    if L == 0:
        return k, v
    v_q = fake_quant_v_per_token(v, bits=bits, group_size=group_size)
    k_q = torch.empty_like(k)

    # Identify contiguous runs of identical unit_id in chronological order
    uids = np.asarray(unit_ids_np, dtype=np.int64)
    small_indices: list[int] = []
    i = 0
    while i < L:
        u = int(uids[i])
        j = i + 1
        while j < L and int(uids[j]) == u:
            j += 1
        run_len = j - i
        if run_len >= 16:
            k_q[i:j] = fake_quant_k_per_channel(k[i:j], bits=bits, group_size=group_size)
        else:
            small_indices.extend(range(i, j))
        i = j

    if small_indices:
        idx_t = torch.tensor(small_indices, dtype=torch.long, device=k.device)
        k_small_q = fake_quant_k_per_channel(k[idx_t], bits=bits, group_size=group_size)
        k_q[idx_t] = k_small_q

    return k_q, v_q


def build_unit_ids_for_positions(
    physical_cached_len: int,
    sem_unit_ids: np.ndarray | None,
    retained_positions: np.ndarray | None,
    *,
    history_grouping: str,
    bimodal: bool,
    tools_block_size: int = 256,
    fixed_block_size: int = 256,
) -> np.ndarray:
    """Construct canonical grouping IDs [L] for all physical tokens.

    - ``fixed_256``: groups ALL tokens strictly by logical position ``pos // fixed_block_size``.
    - ``semseg_47d`` / ``random`` / ``turn`` / ``token``:
      - System ``<tools>`` (``uid == -1``) are partitioned into ``tools_block_size`` logical
        blocks ``-1000 - (pos // tools_block_size)`` so active tool schemas promote while
        unused schemas rest in INT4 cleanly and fairly against ``fixed_256``.
      - Oversized non-system containers (``bimodal and uid == CONTAINER_SEM_UNIT_ID``) stay
        fine-grained as unique token units or container tokens so individual lines/fields compete.
    """
    L = int(physical_cached_len)
    if retained_positions is not None and len(retained_positions) >= L:
        log_pos = np.asarray(retained_positions[:L], dtype=np.int64)
    else:
        log_pos = np.arange(L, dtype=np.int64)

    if history_grouping == "fixed_256":
        return (log_pos // max(16, int(fixed_block_size))).astype(np.int64)

    if sem_unit_ids is None or len(sem_unit_ids) < L:
        # Fallback if tracker metadata unavailable: fine-grained turn/block IDs
        return (log_pos // max(16, int(fixed_block_size))).astype(np.int64)

    raw_uids = np.asarray(sem_unit_ids[:L], dtype=np.int64).copy()
    if history_grouping == "token":
        # Treat every non-system token as its own fine-grained selection unit,
        # while partitioning system <tools> identically by tools_block_size for fairness.
        sys_mask = raw_uids == -1
        out = np.arange(1_000_000, 1_000_000 + L, dtype=np.int64)
        if sys_mask.any():
            out[sys_mask] = -1000 - (log_pos[sys_mask] // max(16, int(tools_block_size)))
        return out

    # Partition system <tools> blocks identically into fixed sub-blocks
    sys_mask = raw_uids == -1
    if sys_mask.any():
        raw_uids[sys_mask] = -1000 - (log_pos[sys_mask] // max(16, int(tools_block_size)))

    if bimodal:
        # Individual tokens in oversized data containers become unique fine-grained unit IDs
        # (>= 10_000_000) so only relevant lines within giant tool payloads are promoted/kept.
        cont_pos = np.flatnonzero(raw_uids == CONTAINER_SEM_UNIT_ID)
        if cont_pos.size > 0:
            raw_uids[cont_pos] = 10_000_000 + cont_pos

    return raw_uids


def _pool_scores_if_needed(
    physical_cached_len: int,
    cand_indices: torch.Tensor,
    cand_scores: torch.Tensor,
    pool_kernel: int,
) -> torch.Tensor:
    if pool_kernel <= 1 or cand_indices.numel() == 0:
        return cand_scores.float()
    full_scores = torch.zeros(physical_cached_len, dtype=torch.float32, device=cand_indices.device)
    full_scores[cand_indices] = cand_scores.float()
    pad = pool_kernel // 2
    pooled_full = torch.nn.functional.max_pool1d(
        full_scores.view(1, 1, -1), kernel_size=pool_kernel, stride=1, padding=pad
    ).view(-1)
    return pooled_full[cand_indices]


def allocate_3tier_plan(
    *,
    physical_cached_len: int,
    cand_indices: np.ndarray,
    cand_scores: np.ndarray,
    mandatory: np.ndarray,
    unit_ids_full: np.ndarray,
    cur_tiers: np.ndarray,
    generated_len: int,
    budget_bf16_eq: float,
    retained_positions: np.ndarray | None = None,
    system_end_pos: int = 0,
    allow_promote: bool = True,
    kivi4_only: bool = False,
    two_pool_bf16_int4: bool = False,
    hot_frac: float = 0.30,
    active_decode_protect: int = 1024,
    hysteresis_z: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Allocate target precision tier in {-1, 0, 1, 2} for all ``physical_cached_len`` tokens.

    Enforces strict GPU byte invariant:
      ``n_bf16 * 1.0 + n_int8 * 0.5625 + n_int4 * 0.3125 <= budget_bf16_eq + 1e-4``.
    """
    L = int(physical_cached_len)
    target_tiers = np.full(L, TIER_BF16, dtype=np.int8)

    mand_bf16_cost = float(len(mandatory) * COST_BF16)
    rem_budget = max(0.0, float(budget_bf16_eq) - mand_bf16_cost)

    if len(cand_indices) == 0 or (len(cand_indices) * COST_BF16 <= rem_budget):
        return target_tiers, {
            "case": "all_bf16",
            "bf16_tokens": L,
            "int8_tokens": 0,
            "int4_tokens": 0,
            "evicted_tokens": 0,
            "gpu_bf16_eq_used": round(float(L * COST_BF16), 3),
            "gpu_bf16_eq_budget": float(budget_bf16_eq),
            "protected_tokens": 0,
        }

    cand_idx_np = np.asarray(cand_indices, dtype=np.int64)
    scores_np = np.asarray(cand_scores, dtype=np.float64)
    cand_uids = unit_ids_full[cand_idx_np]
    cand_cur_tiers = cur_tiers[cand_idx_np]

    # Fair Fix 1 + Law #4: Protect BOTH system <tools> blocks (retained_positions < system_end_pos)
    # AND active current-turn decode tokens ([L - min(generated_len, 1024), L)) identically
    # across ALL methods (no hard eviction; minimum INT4, free to promote INT4 <-> INT8).
    if system_end_pos > 0 and retained_positions is not None and len(retained_positions) >= L:
        cand_log_pos = np.asarray(retained_positions[:L], dtype=np.int64)[cand_idx_np]
        cand_sys_mask = cand_log_pos < int(system_end_pos)
    else:
        cand_sys_mask = np.zeros(cand_idx_np.size, dtype=np.bool_)

    prot_len = min(max(0, int(generated_len)), int(active_decode_protect))
    prot_start = L - prot_len
    cand_decode_prot_mask = cand_idx_np >= prot_start
    cand_prot_mask = cand_sys_mask | cand_decode_prot_mask

    # Group candidate local positions by canonical unit ID
    groups: dict[int, list[int]] = {}
    for loc_i, uid_int in enumerate(cand_uids.tolist()):
        groups.setdefault(uid_int, []).append(loc_i)

    score_std = float(np.std(scores_np)) if scores_np.size > 1 else 0.0
    hyst_bonus = float(hysteresis_z) * score_std

    hot_tier = TIER_BF16 if two_pool_bf16_int4 else TIER_INT8
    hot_cost = COST_BF16 if two_pool_bf16_int4 else COST_INT8
    upgrade_cost = (COST_BF16 - COST_INT4) if two_pool_bf16_int4 else UPGRADE_COST_4_TO_8

    # Build unit descriptors: (priority_score, uid_int, loc_np, is_protected, majority_hot)
    units: list[dict[str, Any]] = []
    for uid_int, loc_list in groups.items():
        loc_np = np.asarray(loc_list, dtype=np.int64)
        vals = scores_np[loc_np]
        n = vals.size
        k = max(1, (n + 4) // 5)  # exact Top-20% mean
        if k >= n:
            sc = float(vals.mean())
        else:
            sc = float(np.partition(vals, n - k)[n - k :].mean())
        t_cur = cand_cur_tiers[loc_np]
        maj_hot = int((t_cur == hot_tier).sum()) * 2 >= n
        eff_sc = sc + (hyst_bonus if maj_hot else 0.0)
        is_prot = bool(cand_prot_mask[loc_np].any())
        units.append(
            {
                "uid": uid_int,
                "score": eff_sc,
                "raw_score": sc,
                "loc": loc_np,
                "size": n,
                "is_prot": is_prot,
            }
        )

    cand_tiers = np.full(cand_idx_np.size, TIER_EVICT, dtype=np.int8)
    total_int4_cost = float(cand_idx_np.size) * COST_INT4
    hot_budget = min(float(cand_idx_np.size) * hot_cost, max(0.0, float(hot_frac) * rem_budget))
    # Continuous C^0 threshold: stay in zero-eviction Case A ONLY while surplus leaves >= hot_budget
    # for hot-tier tokens (preventing Case A hot-tier starvation and Case A <-> Case B cliff jumps!).
    zero_evict_possible = (
        (total_int4_cost <= rem_budget + 1e-9)
        and (((rem_budget - total_int4_cost) * (hot_cost / upgrade_cost)) >= (hot_budget - 1e-9))
    )

    if kivi4_only:
        mode_tag = "kivi4_no_evict" if total_int4_cost <= rem_budget + 1e-9 else "kivi4_evict"
        if total_int4_cost <= rem_budget + 1e-9:
            cand_tiers[:] = TIER_INT4
        else:
            # Protect <tools> + active decode identically in kivi4_only, then pack highest-score history
            rem = rem_budget
            sys_locs = np.flatnonzero(cand_sys_mask)
            dec_locs = np.flatnonzero(~cand_sys_mask & cand_decode_prot_mask)
            prot_ordered = np.concatenate([sys_locs, dec_locs])
            if prot_ordered.size > 0:
                max_p = int((rem + 1e-9) // COST_INT4)
                keep_p = prot_ordered[:max_p] if prot_ordered.size > max_p else prot_ordered
                cand_tiers[keep_p] = TIER_INT4
                rem -= float(keep_p.size) * COST_INT4
            units.sort(key=lambda u: u["score"], reverse=True)
            for u in units:
                if rem + 1e-9 < COST_INT4:
                    break
                unassigned = u["loc"][cand_tiers[u["loc"]] == TIER_EVICT]
                n_u = int(unassigned.size)
                if n_u == 0:
                    continue
                need = n_u * COST_INT4
                if need <= rem + 1e-9:
                    cand_tiers[unassigned] = TIER_INT4
                    rem -= need
                else:
                    max_tok = int((rem + 1e-9) // COST_INT4)
                    if max_tok > 0:
                        u_vals = scores_np[unassigned]
                        top_loc = unassigned[np.argpartition(u_vals, n_u - max_tok)[n_u - max_tok :]]
                        cand_tiers[top_loc] = TIER_INT4
                        rem -= max_tok * COST_INT4
                    rem = 0.0
                    break
    elif zero_evict_possible:
        # Smooth Case A: ZERO hard eviction AND >= hot_frac * rem_budget guaranteed in hot_tier
        mode_tag = "case_a_2pool_zero_evict" if two_pool_bf16_int4 else "case_a_zero_evict"
        cand_tiers[:] = TIER_INT4
        surplus = rem_budget - total_int4_cost
        units.sort(key=lambda u: u["score"], reverse=True)

        for u in units:
            if surplus + 1e-9 < upgrade_cost:
                break
            loc_np = u["loc"]
            if allow_promote:
                eligible = loc_np
            else:
                eligible = loc_np[cand_cur_tiers[loc_np] >= hot_tier]
            n_elig = int(eligible.size)
            if n_elig == 0:
                continue
            delta = n_elig * upgrade_cost
            if delta <= surplus + 1e-9:
                cand_tiers[eligible] = hot_tier
                surplus -= delta
            else:
                max_up = int((surplus + 1e-9) // upgrade_cost)
                if max_up > 0:
                    e_vals = scores_np[eligible]
                    top_loc = eligible[np.argpartition(e_vals, n_elig - max_up)[n_elig - max_up :]]
                    cand_tiers[top_loc] = hot_tier
                    surplus -= max_up * upgrade_cost
                surplus = 0.0
                break
    else:
        # Smooth Case B: Keep protected (<tools> + active decode) in >= INT4, reserve hot_frac
        # in crisp hot_tier (BF16 for 2-pool, INT8 for 3-tier), fill remaining with INT4, evict tail.
        mode_tag = "case_b_2pool" if two_pool_bf16_int4 else "case_b_3tier"
        rem_bytes = rem_budget

        # Pass 1: Protect system <tools> first, then newest active current-turn decode tokens
        sys_locs = np.flatnonzero(cand_sys_mask)
        dec_locs = np.flatnonzero(~cand_sys_mask & cand_decode_prot_mask)
        if sys_locs.size > 0:
            max_sys = int((rem_bytes + 1e-9) // COST_INT4)
            kept_sys = sys_locs[:max_sys] if sys_locs.size > max_sys else sys_locs
            cand_tiers[kept_sys] = TIER_INT4
            rem_bytes -= float(kept_sys.size) * COST_INT4
        if dec_locs.size > 0 and rem_bytes + 1e-9 >= COST_INT4:
            max_dec = int((rem_bytes + 1e-9) // COST_INT4)
            kept_dec = dec_locs[-max_dec:] if dec_locs.size > max_dec else dec_locs
            cand_tiers[kept_dec] = TIER_INT4
            rem_bytes -= float(kept_dec.size) * COST_INT4

        # Pass 2: Allocate hot_tier quota up to `hot_budget` (by unit score descending)
        hot_avail = min(hot_budget, rem_bytes + float((cand_tiers == TIER_INT4).sum()) * COST_INT4)
        units.sort(key=lambda u: u["score"], reverse=True)
        hot_used = 0.0

        for u in units:
            if rem_bytes + 1e-9 < upgrade_cost or hot_used + hot_cost > hot_avail + 1e-9:
                break
            loc_np = u["loc"]
            if not allow_promote:
                eligible = loc_np[cand_cur_tiers[loc_np] >= hot_tier]
            else:
                eligible = loc_np
            if eligible.size == 0:
                continue

            extra_costs = np.where(cand_tiers[eligible] == TIER_INT4, upgrade_cost, hot_cost)
            need_bytes = float(extra_costs.sum())
            hot_inc = float(eligible.size) * hot_cost
            if hot_inc <= (hot_avail - hot_used + 1e-9) and need_bytes <= (rem_bytes + 1e-9):
                cand_tiers[eligible] = hot_tier
                hot_used += hot_inc
                rem_bytes -= need_bytes
            else:
                order_e = np.argsort(-scores_np[eligible])
                for pos_e in eligible[order_e]:
                    if hot_cost > (hot_avail - hot_used + 1e-9):
                        break
                    c_need = upgrade_cost if cand_tiers[pos_e] == TIER_INT4 else hot_cost
                    if c_need <= (rem_bytes + 1e-9):
                        cand_tiers[pos_e] = hot_tier
                        hot_used += hot_cost
                        rem_bytes -= c_need
                break

        # Pass 3: Fill remaining rem_bytes with warm INT4 by unit score descending
        for u in units:
            if rem_bytes + 1e-9 < COST_INT4:
                break
            loc_np = u["loc"]
            unassigned = loc_np[cand_tiers[loc_np] == TIER_EVICT]
            n_un = int(unassigned.size)
            if n_un == 0:
                continue
            need = n_un * COST_INT4
            if need <= rem_bytes + 1e-9:
                cand_tiers[unassigned] = TIER_INT4
                rem_bytes -= need
            else:
                max_tok = int((rem_bytes + 1e-9) // COST_INT4)
                if max_tok > 0:
                    u_vals = scores_np[unassigned]
                    top_loc = unassigned[np.argpartition(u_vals, n_un - max_tok)[n_un - max_tok :]]
                    cand_tiers[top_loc] = TIER_INT4
                    rem_bytes -= max_tok * COST_INT4
                rem_bytes = 0.0
                break

    target_tiers[cand_idx_np] = cand_tiers

    n_bf16 = int((target_tiers == TIER_BF16).sum())
    n_int8 = int((target_tiers == TIER_INT8).sum())
    n_int4 = int((target_tiers == TIER_INT4).sum())
    n_evict = int((target_tiers == TIER_EVICT).sum())
    used_eq = n_bf16 * COST_BF16 + n_int8 * COST_INT8 + n_int4 * COST_INT4
    assert used_eq <= float(budget_bf16_eq) + 1e-3, (
        f"Byte-budget invariant violated! used={used_eq:.4f} > budget={budget_bf16_eq} "
        f"(bf16={n_bf16}, int8={n_int8}, int4={n_int4}, mode={mode_tag})"
    )

    stats = {
        "case": mode_tag,
        "bf16_tokens": n_bf16,
        "int8_tokens": n_int8,
        "int4_tokens": n_int4,
        "evicted_tokens": n_evict,
        "gpu_bf16_eq_used": round(used_eq, 3),
        "gpu_bf16_eq_budget": float(budget_bf16_eq),
        "protected_tokens": int(cand_prot_mask.sum()),
    }
    return target_tiers, stats


class SessionReversibleKVStore:
    """Per-session reversible precision state & CPU INT8 backup pool."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        enable_cpu_backup: bool = True,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.enable_cpu_backup = bool(enable_cpu_backup)
        self.slot_tier: dict[int, int] = {}
        self.slot_to_row: dict[int, int] = {}
        self.free_rows: list[int] = []
        self._cap = 4096 if self.enable_cpu_backup else 0
        self._next_row = 0
        # Stores the Fake-INT8 K/V restoration target on CPU in bf16 for reversible plans only.
        if self.enable_cpu_backup:
            self.cpu_k = torch.empty(
                (self.num_layers, self._cap, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device="cpu",
            )
            self.cpu_v = torch.empty(
                (self.num_layers, self._cap, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device="cpu",
            )
        else:
            self.cpu_k = None
            self.cpu_v = None
        self.total_promoted_4to8 = 0
        self.total_demoted_to4 = 0
        self.system_end_pos: int | None = None

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._cap:
            return
        new_cap = self._cap
        while new_cap < needed:
            new_cap *= 2
        new_k = torch.empty(
            (self.num_layers, new_cap, self.num_kv_heads, self.head_dim),
            dtype=torch.bfloat16,
            device="cpu",
        )
        new_v = torch.empty(
            (self.num_layers, new_cap, self.num_kv_heads, self.head_dim),
            dtype=torch.bfloat16,
            device="cpu",
        )
        new_k[:, : self._cap] = self.cpu_k
        new_v[:, : self._cap] = self.cpu_v
        self.cpu_k = new_k
        self.cpu_v = new_v
        self._cap = new_cap

    def _alloc_rows(self, slots: list[int]) -> list[int]:
        rows: list[int] = []
        for sl in slots:
            row = self.slot_to_row.get(sl)
            if row is None:
                if self.free_rows:
                    row = self.free_rows.pop()
                else:
                    row = self._next_row
                    self._next_row += 1
                    if self._next_row > self._cap:
                        self._ensure_capacity(self._next_row)
                self.slot_to_row[sl] = row
            rows.append(row)
        return rows

    def get_current_tiers(self, slots_np: np.ndarray) -> np.ndarray:
        out = np.empty(len(slots_np), dtype=np.int8)
        st = self.slot_tier
        for i, s in enumerate(slots_np.tolist()):
            out[i] = st.get(s, TIER_BF16)
        return out

    def apply_transitions(
        self,
        kv_cache: Any,
        old_slots_gpu: torch.Tensor,
        target_tiers_np: np.ndarray,
        unit_ids_np: np.ndarray,
    ) -> dict[str, Any]:
        """Execute exact in-place KIVI fake quantization and CPU->GPU INT8 restorations."""
        device = old_slots_gpu.device
        old_slots_np = old_slots_gpu.detach().cpu().numpy().astype(np.int64)
        cur_tiers_np = self.get_current_tiers(old_slots_np)
        L = len(old_slots_np)

        # Group transitions
        idx_2_to_1: list[int] = []  # BF16 -> INT8
        idx_2_to_0: list[int] = []  # BF16 -> INT4 (also save Fake-INT8 backup to CPU!)
        idx_1_to_0: list[int] = []  # INT8 -> INT4 (CPU already has Fake-INT8!)
        idx_0_to_1: list[int] = []  # INT4 -> INT8 (RESTORE Fake-INT8 from CPU -> GPU!)
        idx_evict: list[int] = []   # ANY -> EVICT

        for i in range(L):
            old_t = int(cur_tiers_np[i])
            new_t = int(target_tiers_np[i])
            if new_t == TIER_EVICT:
                idx_evict.append(i)
            elif old_t == new_t:
                continue
            elif old_t == TIER_BF16 and new_t == TIER_INT8:
                idx_2_to_1.append(i)
            elif old_t == TIER_BF16 and new_t == TIER_INT4:
                idx_2_to_0.append(i)
            elif old_t == TIER_INT8 and new_t == TIER_INT4:
                idx_1_to_0.append(i)
            elif old_t == TIER_INT4 and new_t == TIER_INT8:
                if self.enable_cpu_backup:
                    idx_0_to_1.append(i)
            elif old_t < new_t and new_t == TIER_BF16:
                # Defensive: if an already-quantized slot somehow entered mandatory, restore INT8 if reversible
                if old_t == TIER_INT4 and self.enable_cpu_backup:
                    idx_0_to_1.append(i)

        # Allocate CPU backup rows for newly quantized slots ONLY when CPU backup is enabled
        need_backup_pos = (idx_2_to_1 + idx_2_to_0) if self.enable_cpu_backup else []
        backup_rows = (
            torch.tensor(
                self._alloc_rows([int(old_slots_np[i]) for i in need_backup_pos]),
                dtype=torch.long,
                device="cpu",
            )
            if need_backup_pos
            else None
        )
        n_21 = len(idx_2_to_1)

        # Gather slot tensors on GPU
        t_2to1 = torch.tensor(idx_2_to_1, dtype=torch.long, device=device) if idx_2_to_1 else None
        t_2to0 = torch.tensor(idx_2_to_0, dtype=torch.long, device=device) if idx_2_to_0 else None
        t_1to0 = torch.tensor(idx_1_to_0, dtype=torch.long, device=device) if idx_1_to_0 else None
        t_0to1 = torch.tensor(idx_0_to_1, dtype=torch.long, device=device) if idx_0_to_1 else None

        slots_21 = old_slots_gpu[t_2to1] if t_2to1 is not None else None
        slots_20 = old_slots_gpu[t_2to0] if t_2to0 is not None else None
        slots_10 = old_slots_gpu[t_1to0] if t_1to0 is not None else None
        slots_01 = old_slots_gpu[t_0to1] if t_0to1 is not None else None

        u_21 = unit_ids_np[idx_2_to_1] if idx_2_to_1 else None
        u_20 = unit_ids_np[idx_2_to_0] if idx_2_to_0 else None
        u_10 = unit_ids_np[idx_1_to_0] if idx_1_to_0 else None

        restore_rows = (
            torch.tensor(
                [self.slot_to_row[int(old_slots_np[i])] for i in idx_0_to_1],
                dtype=torch.long,
                device="cpu",
            )
            if idx_0_to_1
            else None
        )

        # Apply transitions layer-by-layer to keep temporary GPU footprint tiny (<15 MB)
        if slots_21 is not None or slots_20 is not None or slots_10 is not None or slots_01 is not None:
            for li in range(self.num_layers):
                k_layer = kv_cache.k_cache(li)
                v_layer = kv_cache.v_cache(li)
                flat_k = k_layer.reshape(k_layer.shape[0] * k_layer.shape[1], *k_layer.shape[2:])
                flat_v = v_layer.reshape(v_layer.shape[0] * v_layer.shape[1], *v_layer.shape[2:])

                # 1. BF16 -> INT8 (write Fake-INT8 to GPU + optional CPU backup)
                if slots_21 is not None and u_21 is not None:
                    k21_q8, v21_q8 = fake_quant_kv_by_units(
                        flat_k[slots_21], flat_v[slots_21], u_21, bits=8
                    )
                    flat_k[slots_21] = k21_q8
                    flat_v[slots_21] = v21_q8
                    if self.enable_cpu_backup and backup_rows is not None:
                        r21 = backup_rows[:n_21]
                        assert self.cpu_k is not None and self.cpu_v is not None
                        self.cpu_k[li, r21] = k21_q8.detach().to(dtype=torch.bfloat16, device="cpu")
                        self.cpu_v[li, r21] = v21_q8.detach().to(dtype=torch.bfloat16, device="cpu")

                # 2. BF16 -> INT4 (optional Fake-INT8 backup to CPU, write Fake-INT4 to GPU)
                if slots_20 is not None and u_20 is not None:
                    k_raw = flat_k[slots_20]
                    v_raw = flat_v[slots_20]
                    if self.enable_cpu_backup and backup_rows is not None:
                        k20_q8, v20_q8 = fake_quant_kv_by_units(k_raw, v_raw, u_20, bits=8)
                        r20 = backup_rows[n_21:]
                        assert self.cpu_k is not None and self.cpu_v is not None
                        self.cpu_k[li, r20] = k20_q8.detach().to(dtype=torch.bfloat16, device="cpu")
                        self.cpu_v[li, r20] = v20_q8.detach().to(dtype=torch.bfloat16, device="cpu")
                    k20_q4, v20_q4 = fake_quant_kv_by_units(k_raw, v_raw, u_20, bits=4)
                    flat_k[slots_20] = k20_q4
                    flat_v[slots_20] = v20_q4

                # 3. INT8 -> INT4
                if slots_10 is not None and u_10 is not None:
                    k10_q4, v10_q4 = fake_quant_kv_by_units(
                        flat_k[slots_10], flat_v[slots_10], u_10, bits=4
                    )
                    flat_k[slots_10] = k10_q4
                    flat_v[slots_10] = v10_q4

                # 4. INT4 -> INT8 (Reversible Promotion from CPU Fake-INT8 backup!)
                if slots_01 is not None and restore_rows is not None and self.enable_cpu_backup:
                    assert self.cpu_k is not None and self.cpu_v is not None
                    flat_k[slots_01] = self.cpu_k[li, restore_rows].to(
                        device=device, dtype=flat_k.dtype, non_blocking=False
                    )
                    flat_v[slots_01] = self.cpu_v[li, restore_rows].to(
                        device=device, dtype=flat_v.dtype, non_blocking=False
                    )

        # Update tier map and recycle evicted rows
        for i in idx_2_to_1:
            self.slot_tier[int(old_slots_np[i])] = TIER_INT8
        for i in idx_2_to_0:
            self.slot_tier[int(old_slots_np[i])] = TIER_INT4
        for i in idx_1_to_0:
            self.slot_tier[int(old_slots_np[i])] = TIER_INT4
        for i in idx_0_to_1:
            self.slot_tier[int(old_slots_np[i])] = TIER_INT8
        for i in idx_evict:
            sl = int(old_slots_np[i])
            self.slot_tier.pop(sl, None)
            row = self.slot_to_row.pop(sl, None)
            if row is not None:
                self.free_rows.append(row)

        promoted = len(idx_0_to_1)
        demoted_to4 = len(idx_2_to_0) + len(idx_1_to_0)
        self.total_promoted_4to8 += promoted
        self.total_demoted_to4 += demoted_to4

        # Simulated 4-bit CPU residual size (bits = 4 * n_active_rows * num_layers * 2 * n_kv * head_dim)
        active_backup_rows = len(self.slot_to_row)
        cpu_res_4bit_mb = (
            active_backup_rows * self.num_layers * 2 * self.num_kv_heads * self.head_dim * 0.5
        ) / (1024.0 * 1024.0)

        return {
            "promoted_int4_to_int8_tokens": promoted,
            "demoted_to_int4_tokens": demoted_to4,
            "newly_int8_tokens": len(idx_2_to_1),
            "evicted_tokens_step": len(idx_evict),
            "total_promoted_4to8_cum": self.total_promoted_4to8,
            "active_cpu_backup_slots": active_backup_rows,
            "est_cpu_4bit_residual_mb": round(cpu_res_4bit_mb, 2),
        }


@dataclass(frozen=True)
class Reversible3TierPlan:
    """Improvement C: 3-Tier Reversible Mixed-Precision Eviction Plan inside Mini-SGLang."""

    name: str = "semseg_rev3tier"
    budget: int = 1536
    sink_tokens: int = 16
    observation_window: int = 8
    recent_tokens: int = 128
    query_group_pooling: str = "mean"
    anchor_budget: int | None = 32
    num_stages: int = 4
    stage_fusion: str = "max"
    bimodal_container_tau: int = 1024
    pool_kernel: int = 7
    history_grouping: str = "semseg_47d"
    allow_promote: bool = True
    kivi4_only: bool = False
    two_pool_bf16_int4: bool = False
    hot_frac: float = 0.30
    active_decode_protect: int = 1024
    tools_block_size: int = 256
    fixed_block_size: int = 256
    hysteresis_z: float = 0.05
    layer_range_frac: tuple[float, float] = (0.0, 1.0)
    requires_page_size_one: bool = True
    requires_logical_positions: bool = False
    requires_kv_view: bool = True
    requires_v_view: bool = False
    requires_query_observation: bool = True
    requires_kv_phase_ids: bool = False
    requires_semantic_segments: bool = True
    shared_index_across_layers_heads: bool = True
    uses_shared_layer_aggregation: bool = True
    is_reversible_mixed_precision: bool = True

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

    def select_reversible_streaming(
        self,
        physical_cached_len: int,
        device: torch.device,
        views_iter: Any,
        sem_unit_ids: torch.Tensor | None,
        retained_positions: torch.Tensor | None,
        cur_tiers: np.ndarray,
        generated_len: int,
        system_end_pos: int = 0,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, dict[str, Any]]:
        L = int(physical_cached_len)
        pin_prefix = int(os.environ.get("MINISGL_PIN_PREFIX_TOKENS", "0") or 0)
        mandatory = _mandatory_indices(L, self.sink_tokens, self.recent_tokens, pin_prefix, device)
        cand = _candidate_indices(L, mandatory, device)

        sem_np = (
            sem_unit_ids[:L].detach().cpu().numpy()
            if sem_unit_ids is not None and len(sem_unit_ids) >= L
            else None
        )
        pos_np = (
            retained_positions[:L].detach().cpu().numpy()
            if retained_positions is not None and len(retained_positions) >= L
            else None
        )
        unit_ids_full = build_unit_ids_for_positions(
            physical_cached_len=L,
            sem_unit_ids=sem_np,
            retained_positions=pos_np,
            history_grouping=self.history_grouping,
            bimodal=(self.bimodal_container_tau > 0),
            tools_block_size=self.tools_block_size,
            fixed_block_size=self.fixed_block_size,
        )

        if cand.numel() == 0 or L <= self.budget:
            keep_all = torch.arange(L, dtype=torch.long, device=device)
            return keep_all, np.full(L, TIER_BF16, dtype=np.int8), unit_ids_full, {
                "case": "all_bf16",
                "bf16_tokens": L,
                "int8_tokens": 0,
                "int4_tokens": 0,
                "evicted_tokens": 0,
                "gpu_bf16_eq_used": float(L),
                "gpu_bf16_eq_budget": float(self.budget),
                "protected_tokens": 0,
            }

        acc_scores: torch.Tensor | None = None
        valid_layers = 0
        for v in views_iter:
            s = _compute_layer_shared_scores(
                v,
                cand,
                anchor_budget=self.anchor_budget,
                query_group_pooling=self.query_group_pooling,
                stage_fusion=self.stage_fusion,
                query_score_mode="mean",
            )
            if s is not None:
                acc_scores = s if acc_scores is None else (acc_scores + s)
                valid_layers += 1

        if acc_scores is None or valid_layers == 0:
            keep_all = torch.arange(L, dtype=torch.long, device=device)
            return keep_all, np.full(L, TIER_BF16, dtype=np.int8), unit_ids_full, {
                "case": "fallback_all_bf16",
                "bf16_tokens": L,
                "int8_tokens": 0,
                "int4_tokens": 0,
                "evicted_tokens": 0,
                "gpu_bf16_eq_used": float(L),
                "gpu_bf16_eq_budget": float(self.budget),
                "protected_tokens": 0,
            }

        cand_scores = _pool_scores_if_needed(L, cand, acc_scores / valid_layers, self.pool_kernel)
        cand_np = cand.detach().cpu().numpy()
        scores_np = cand_scores.detach().cpu().numpy()
        mand_np = mandatory.detach().cpu().numpy()

        target_tiers, stats = allocate_3tier_plan(
            physical_cached_len=L,
            cand_indices=cand_np,
            cand_scores=scores_np,
            mandatory=mand_np,
            unit_ids_full=unit_ids_full,
            cur_tiers=cur_tiers,
            generated_len=generated_len,
            budget_bf16_eq=float(self.budget),
            retained_positions=pos_np,
            system_end_pos=int(system_end_pos),
            allow_promote=self.allow_promote,
            kivi4_only=self.kivi4_only,
            two_pool_bf16_int4=self.two_pool_bf16_int4,
            hot_frac=self.hot_frac,
            active_decode_protect=self.active_decode_protect,
            hysteresis_z=self.hysteresis_z,
        )

        keep_pos_np = np.flatnonzero(target_tiers != TIER_EVICT)
        keep_1d = torch.from_numpy(keep_pos_np).to(device=device, dtype=torch.long)
        return keep_1d, target_tiers, unit_ids_full, stats
