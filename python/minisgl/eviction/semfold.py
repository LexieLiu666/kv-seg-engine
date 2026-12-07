"""Boundary-Triggered Closure-Time Episode State Folding (SemFold) for Mini-SGLang.

First-principles semantic-boundary KV cache management (ZERO fake quantization,
ZERO bimodal container hacks, ZERO CPU KV backup, 0.0 MB Zero-KV-Copy page-table reuse):

1. Working-to-Episodic Lifecycle Asymmetry:
   - The currently active (open) episode stays high-fidelity working memory (protected up to
     `open_cap_frac` of history budget so ongoing reasoning/tool loops are never severed mid-thought).
   - Every completed (closed) episode (`0 <= uid < active_uid`) is folded into a compact
     **Episode Skeleton** (`Contextual Frame Header + Closure-Salient Outcome Needles`).

2. Closure-Time Salience Freezing:
   - The first time an episode transitions from Open -> Closed (`cut == True`), its internal
     token attention scores under the boundary-transition query are normalized and frozen in a
     tiny CPU metadata dict (`closed_salience[logical_pos]`).
   - Subsequent compactions many sessions/turns later combine frozen closure salience with live
     attention (`0.5 * s_close + 0.5 * s_live`), preventing unrelated future queries from
     overwriting past episodes' true outcome facts.

3. Anti-Starvation Skeleton Floor + Relevance Water-Filling:
   - Every closed episode receives a guaranteed minimal skeleton (`Frame Header` + top closure
     needles) so old sessions/milestones are never wiped out all-or-nothing, eliminating the
     Granularity-Packing Paradox while keeping exact budget parity (`0.0 MB` copy).

Controlled boundary variants share 100% IDENTICAL folding & scoring logic — ONLY the boundary
partition changes:
  - `semfold-<B>`       : Frozen 47D Invariant MLP boundaries
  - `semfold_cent-<B>`  : Zero-training online anisotropy-centered multi-depth boundaries
  - `random_fold-<B>`   : Matched-rate random message boundaries
  - `fixed512_fold-<B>` : Fixed 512-token logical block boundaries
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from minisgl.eviction.base import LayerEvictionView
from minisgl.eviction.semseg import (
    _candidate_indices,
    _compute_layer_shared_scores,
    _mandatory_indices,
)
from minisgl.utils import init_logger

logger = init_logger(__name__)


@dataclass
class SessionEpisodeFoldState:
    """Lightweight per-session CPU metadata (~few KB) for closure-time episode folding."""

    # logical_pos -> normalized intra-episode closure salience in [0.0, 1.0]
    closed_salience: dict[int, float] = field(default_factory=dict)
    # episode_uid -> set of logical_pos forming the episode's initial H-token Contextual Frame
    episode_frame_pos: dict[int, set[int]] = field(default_factory=dict)
    # episode_uids that have already had their closure-time salience snapshot frozen
    folded_uids: set[int] = field(default_factory=set)

    def prune_dropped_positions(self, kept_log_pos_set: set[int]) -> None:
        if len(self.closed_salience) > len(kept_log_pos_set) + 512:
            self.closed_salience = {
                p: v for p, v in self.closed_salience.items() if p in kept_log_pos_set
            }


def _pool_1d_scores(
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


def build_fold_unit_ids(
    physical_cached_len: int,
    sem_unit_ids: np.ndarray | None,
    retained_positions: np.ndarray | None,
    *,
    history_grouping: str,
    fixed_block_size: int = 512,
    system_end_pos: int = 0,
) -> np.ndarray:
    """Build canonical episode IDs [L]: `-1` for system prefix, `>= 0` monotonic episode IDs."""
    L = int(physical_cached_len)
    if retained_positions is not None and len(retained_positions) >= L:
        log_pos = np.asarray(retained_positions[:L], dtype=np.int64)
    else:
        log_pos = np.arange(L, dtype=np.int64)

    if history_grouping == "fixed_512":
        # Strictly partition non-system history into fixed logical blocks while keeping system == -1 identically
        out = np.empty(L, dtype=np.int64)
        if sem_unit_ids is not None and len(sem_unit_ids) >= L:
            sys_mask = np.asarray(sem_unit_ids[:L], dtype=np.int64) == -1
        elif system_end_pos > 0:
            sys_mask = log_pos < int(system_end_pos)
        else:
            sys_mask = np.zeros(L, dtype=np.bool_)
        out[sys_mask] = -1
        if (~sys_mask).any():
            base_pos = int(log_pos[~sys_mask].min())
            out[~sys_mask] = (log_pos[~sys_mask] - base_pos) // max(32, int(fixed_block_size))
        return out

    if sem_unit_ids is None or len(sem_unit_ids) < L:
        return (log_pos // max(32, int(fixed_block_size))).astype(np.int64)

    raw = np.asarray(sem_unit_ids[:L], dtype=np.int64).copy()
    # Map any unassigned (-2) tail tokens to the latest active episode ID (or 0)
    non_sys = raw >= 0
    latest_uid = int(raw[non_sys].max()) if non_sys.any() else 0
    unassigned = raw < -1
    if unassigned.any():
        raw[unassigned] = latest_uid
    return raw


def _select_inside_episode(
    loc_np: np.ndarray,
    log_pos_ep: np.ndarray,
    live_scores_ep: np.ndarray,
    quota: int,
    frame_pos_set: set[int],
    closed_salience: dict[int, float] | None,
    closure_alpha: float,
) -> np.ndarray:
    """Select exact `quota` local candidate indices inside one episode:
    1) Frame Header tokens (`log_pos in frame_pos_set`) come first;
    2) Remaining slots pick highest-priority needles (`alpha * s_close + (1-alpha) * s_live_norm`).
    """
    n = int(loc_np.size)
    if quota >= n:
        return loc_np
    if quota <= 0:
        return np.empty(0, dtype=np.int64)

    # Normalize live scores inside episode to [0, 1]
    s_min = float(live_scores_ep.min())
    s_max = float(live_scores_ep.max())
    live_norm = (live_scores_ep - s_min) / (s_max - s_min + 1e-8)

    prio = np.empty(n, dtype=np.float64)
    for i in range(n):
        lp = int(log_pos_ep[i])
        if lp in frame_pos_set:
            # Frame Anchor strictly prioritized inside this episode's skeleton
            prio[i] = 2.0 + float(live_norm[i])
        elif closed_salience is not None and lp in closed_salience:
            prio[i] = closure_alpha * float(closed_salience[lp]) + (1.0 - closure_alpha) * float(live_norm[i])
        else:
            prio[i] = float(live_norm[i])

    if quota >= n:
        return loc_np
    top_local = np.argpartition(prio, n - quota)[n - quota :]
    return loc_np[top_local]


def select_episode_fold_1d(
    *,
    physical_cached_len: int,
    cand_indices: np.ndarray,
    cand_scores: np.ndarray,
    mandatory: np.ndarray,
    budget: int,
    unit_ids_full: np.ndarray,
    retained_positions: np.ndarray | None,
    fold_state: SessionEpisodeFoldState,
    frame_tokens: int = 24,
    min_skel_tokens: int = 48,
    open_cap_frac: float = 0.40,
    sys_cap_frac: float = 0.65,
    closure_alpha: float = 0.50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Allocate exact `budget` tokens via Closure-Time Episode State Folding."""
    L = int(physical_cached_len)
    if L <= budget or len(cand_indices) == 0:
        return np.arange(L, dtype=np.int64), {
            "num_episodes": 0,
            "num_closed_episodes": 0,
            "newly_folded": 0,
            "sys_kept": 0,
            "open_kept": 0,
            "closed_kept": 0,
        }

    keep_cand_budget = max(0, int(budget) - int(len(mandatory)))
    if keep_cand_budget <= 0:
        return np.asarray(mandatory[:budget], dtype=np.int64), {
            "num_episodes": 0,
            "num_closed_episodes": 0,
            "newly_folded": 0,
            "sys_kept": 0,
            "open_kept": 0,
            "closed_kept": 0,
        }

    cand_np = np.asarray(cand_indices, dtype=np.int64)
    scores_np = np.asarray(cand_scores, dtype=np.float64)
    if retained_positions is not None and len(retained_positions) >= L:
        log_pos_full = np.asarray(retained_positions[:L], dtype=np.int64)
    else:
        log_pos_full = np.arange(L, dtype=np.int64)

    cand_uids = unit_ids_full[cand_np]
    cand_log_pos = log_pos_full[cand_np]

    # Register initial Frame Header (first `frame_tokens` logical positions) for every unseen history episode
    # using FULL physical sequence (so even if mandatory overlaps or later tokens drop, frame is accurate).
    full_hist_mask = unit_ids_full >= 0
    if full_hist_mask.any():
        full_hist_pos = np.flatnonzero(full_hist_mask)
        full_hist_uids = unit_ids_full[full_hist_pos]
        for uid_val in np.unique(full_hist_uids).tolist():
            uid_int = int(uid_val)
            if uid_int not in fold_state.episode_frame_pos:
                ep_phys = full_hist_pos[full_hist_uids == uid_int]
                ep_lps = np.sort(log_pos_full[ep_phys])
                fold_state.episode_frame_pos[uid_int] = set(int(x) for x in ep_lps[:frame_tokens].tolist())

    # Partition candidate indices into system (`uid == -1`) and history episodes (`uid >= 0`)
    sys_locs = np.flatnonzero(cand_uids == -1)
    hist_groups: dict[int, list[int]] = {}
    for loc_i, u in enumerate(cand_uids.tolist()):
        if u >= 0:
            hist_groups.setdefault(int(u), []).append(loc_i)

    hist_uids = sorted(hist_groups.keys())
    active_uid = hist_uids[-1] if hist_uids else -1
    closed_uids = [u for u in hist_uids if u < active_uid]

    # Closure-Time Salience Freezing for any newly closed episode
    newly_folded = 0
    for u in closed_uids:
        if u not in fold_state.folded_uids:
            loc_np = np.asarray(hist_groups[u], dtype=np.int64)
            vals = scores_np[loc_np]
            v_min = float(vals.min())
            v_max = float(vals.max())
            v_norm = (vals - v_min) / (v_max - v_min + 1e-8)
            for idx_k, loc_k in enumerate(loc_np.tolist()):
                fold_state.closed_salience[int(cand_log_pos[loc_k])] = float(v_norm[idx_k])
            fold_state.folded_uids.add(u)
            newly_folded += 1

    # Step 1: System quota (identical across all boundary methods)
    n_sys = int(sys_locs.size)
    n_hist_total = int(cand_np.size) - n_sys
    max_sys_cap = int(sys_cap_frac * keep_cand_budget)
    if n_hist_total == 0:
        sys_quota = min(n_sys, keep_cand_budget)
    else:
        # Never waste budget: if history doesn't need all of (1 - sys_cap_frac), give surplus to system
        min_needed_hist = min(n_hist_total, keep_cand_budget - max_sys_cap)
        sys_quota = min(n_sys, max(max_sys_cap, keep_cand_budget - min_needed_hist))

    hist_budget = keep_cand_budget - sys_quota

    # Step 2: Open Episode Working-Memory quota
    open_locs = np.asarray(hist_groups[active_uid], dtype=np.int64) if active_uid >= 0 else np.empty(0, dtype=np.int64)
    n_open = int(open_locs.size)
    n_closed_total = n_hist_total - n_open

    if not closed_uids:
        open_quota = min(n_open, hist_budget)
    else:
        open_cap = max(min_skel_tokens, int(open_cap_frac * hist_budget))
        # If closed episodes are smaller than remaining budget, open episode can expand cleanly
        min_closed_need = min(n_closed_total, hist_budget - min(n_open, open_cap))
        open_quota = min(n_open, max(open_cap, hist_budget - min_closed_need))

    closed_budget = hist_budget - open_quota

    # Step 3: Closed Episodes Skeleton Floor + Relevance-Weighted Water-Filling
    ep_quotas: dict[int, int] = {}
    if closed_uids and closed_budget > 0:
        ep_info: list[dict[str, Any]] = []
        for u in closed_uids:
            loc_np = np.asarray(hist_groups[u], dtype=np.int64)
            vals = scores_np[loc_np]
            n_u = int(vals.size)
            k_top = max(1, (n_u + 4) // 5)  # Top-20% proportional relevance
            r_u = float(vals.mean()) if k_top >= n_u else float(np.partition(vals, n_u - k_top)[n_u - k_top :].mean())
            ep_info.append({"uid": u, "loc": loc_np, "size": n_u, "rel": max(0.0, r_u)})

        # Sort by live relevance descending (tie-break: more recent episode first)
        ep_info.sort(key=lambda x: (x["rel"], x["uid"]), reverse=True)
        M = len(ep_info)

        # Pass 1: Anti-starvation minimal skeleton floor (Frame + top closure needles)
        rem_c = closed_budget
        if rem_c >= M * (frame_tokens + 8):
            floor_target = min(min_skel_tokens, rem_c // M)
            for ep in ep_info:
                q_fl = min(ep["size"], floor_target, rem_c)
                ep_quotas[ep["uid"]] = q_fl
                rem_c -= q_fl
        else:
            # Extreme compression (more episodes than floor slots): protect top-ranked episodes' skeletons
            for ep in ep_info:
                if rem_c <= 0:
                    ep_quotas[ep["uid"]] = 0
                    continue
                q_fl = min(ep["size"], min_skel_tokens, rem_c)
                ep_quotas[ep["uid"]] = q_fl
                rem_c -= q_fl

        # Pass 2: Relevance-weighted water-filling for surplus closed_budget
        while rem_c > 0:
            expandable = [ep for ep in ep_info if ep_quotas[ep["uid"]] < ep["size"]]
            if not expandable:
                break
            weights = np.array([ep["rel"] for ep in expandable], dtype=np.float64)
            w_sum = float(weights.sum())
            if w_sum <= 1e-12:
                weights = np.ones(len(expandable), dtype=np.float64) / len(expandable)
            else:
                weights = weights / w_sum

            allocated_any = 0
            for idx_e, ep in enumerate(expandable):
                if rem_c <= 0:
                    break
                cap_rem = ep["size"] - ep_quotas[ep["uid"]]
                share = int(round(weights[idx_e] * rem_c))
                if share <= 0 and idx_e == 0:
                    share = 1
                add_q = min(cap_rem, share, rem_c)
                if add_q > 0:
                    ep_quotas[ep["uid"]] += add_q
                    rem_c -= add_q
                    allocated_any += add_q
            if allocated_any == 0:
                # Distribute remaining 1-by-1 in descending relevance order
                for ep in expandable:
                    if rem_c <= 0:
                        break
                    if ep_quotas[ep["uid"]] < ep["size"]:
                        ep_quotas[ep["uid"]] += 1
                        rem_c -= 1

        # Roll over any unused closed budget back to open_ep, then system (zero wasted slots!)
        if rem_c > 0 and open_quota < n_open:
            add_o = min(n_open - open_quota, rem_c)
            open_quota += add_o
            rem_c -= add_o
        if rem_c > 0 and sys_quota < n_sys:
            add_s = min(n_sys - sys_quota, rem_c)
            sys_quota += add_s
            rem_c -= add_s

    # Step 4: Execute token selection inside system, open episode, and each closed episode
    chosen_locals: list[np.ndarray] = []

    # 4a. System tokens
    if sys_quota > 0 and n_sys > 0:
        if sys_quota >= n_sys:
            chosen_locals.append(sys_locs)
        else:
            s_vals = scores_np[sys_locs]
            top_s = np.argpartition(s_vals, n_sys - sys_quota)[n_sys - sys_quota :]
            chosen_locals.append(sys_locs[top_s])

    # 4b. Open episode tokens
    open_kept = 0
    if open_quota > 0 and n_open > 0:
        sel_open = _select_inside_episode(
            loc_np=open_locs,
            log_pos_ep=cand_log_pos[open_locs],
            live_scores_ep=scores_np[open_locs],
            quota=open_quota,
            frame_pos_set=fold_state.episode_frame_pos.get(active_uid, set()),
            closed_salience=None,
            closure_alpha=0.0,
        )
        chosen_locals.append(sel_open)
        open_kept = int(sel_open.size)

    # 4c. Closed episodes tokens
    closed_kept = 0
    for u in closed_uids:
        q_u = ep_quotas.get(u, 0)
        if q_u <= 0:
            continue
        loc_np = np.asarray(hist_groups[u], dtype=np.int64)
        sel_u = _select_inside_episode(
            loc_np=loc_np,
            log_pos_ep=cand_log_pos[loc_np],
            live_scores_ep=scores_np[loc_np],
            quota=q_u,
            frame_pos_set=fold_state.episode_frame_pos.get(u, set()),
            closed_salience=fold_state.closed_salience,
            closure_alpha=closure_alpha,
        )
        chosen_locals.append(sel_u)
        closed_kept += int(sel_u.size)

    if chosen_locals:
        sel_cand_phys = cand_np[np.concatenate(chosen_locals)]
        keep_all = np.sort(np.concatenate([np.asarray(mandatory, dtype=np.int64), sel_cand_phys]))
    else:
        keep_all = np.sort(np.asarray(mandatory, dtype=np.int64))

    assert keep_all.size <= budget, f"SemFold budget violated: {keep_all.size} > {budget}"
    kept_lps = set(int(x) for x in log_pos_full[keep_all].tolist())
    fold_state.prune_dropped_positions(kept_lps)

    return keep_all, {
        "num_episodes": len(hist_uids),
        "num_closed_episodes": len(closed_uids),
        "newly_folded": newly_folded,
        "sys_kept": sys_quota,
        "open_kept": open_kept,
        "closed_kept": closed_kept,
    }


@dataclass(frozen=True)
class EpisodeFoldEvictionPlan:
    """Closure-Time Episode State Folding plan (0.0 MB Zero-KV-Copy, pure BF16)."""

    name: str = "semfold"
    budget: int = 3072
    sink_tokens: int = 16
    observation_window: int = 8
    recent_tokens: int = 128
    query_group_pooling: str = "mean"
    anchor_budget: int | None = 32
    num_stages: int = 4
    stage_fusion: str = "max"
    pool_kernel: int = 5
    history_grouping: str = "semseg_47d"  # "semseg_47d" | "semseg_centered" | "random" | "fixed_512"
    frame_tokens: int = 24
    min_skel_tokens: int = 48
    open_cap_frac: float = 0.40
    sys_cap_frac: float = 0.65
    closure_alpha: float = 0.50
    fixed_block_size: int = 512
    random_cut_prob: float = 0.10
    bimodal_container_tau: int = 0  # Strictly ZERO bimodal hacks!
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
    uses_episode_folding: bool = True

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
        retained_positions: torch.Tensor | None = None,
        fold_state: SessionEpisodeFoldState | None = None,
    ) -> torch.Tensor:
        L = int(physical_cached_len)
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
            return torch.arange(L, dtype=torch.long, device=device)

        cand_scores = _pool_1d_scores(L, cand, acc_scores / valid_layers, self.pool_kernel)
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
        unit_ids_full = build_fold_unit_ids(
            physical_cached_len=L,
            sem_unit_ids=sem_np,
            retained_positions=pos_np,
            history_grouping=self.history_grouping,
            fixed_block_size=self.fixed_block_size,
        )
        state = fold_state if fold_state is not None else SessionEpisodeFoldState()
        keep_np, stats = select_episode_fold_1d(
            physical_cached_len=L,
            cand_indices=cand.detach().cpu().numpy(),
            cand_scores=cand_scores.detach().cpu().numpy(),
            mandatory=mandatory.detach().cpu().numpy(),
            budget=self.budget,
            unit_ids_full=unit_ids_full,
            retained_positions=pos_np,
            fold_state=state,
            frame_tokens=self.frame_tokens,
            min_skel_tokens=self.min_skel_tokens,
            open_cap_frac=self.open_cap_frac,
            sys_cap_frac=self.sys_cap_frac,
            closure_alpha=self.closure_alpha,
        )
        if stats["newly_folded"] > 0 or stats["num_episodes"] <= 1:
            logger.info_rank0(
                f"[SemFold:{self.name}] L={L}->{keep_np.size} grouping={self.history_grouping} "
                f"eps={stats['num_episodes']} closed={stats['num_closed_episodes']} "
                f"newly_folded={stats['newly_folded']} sys={stats['sys_kept']} "
                f"open={stats['open_kept']} closed_kept={stats['closed_kept']}"
            )
        return torch.from_numpy(keep_np).to(device=device, dtype=torch.long)
