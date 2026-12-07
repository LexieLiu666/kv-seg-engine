from __future__ import annotations

from dataclasses import dataclass

import torch
from minisgl.eviction.base import LayerEvictionView
from minisgl.eviction.r1kv import R1KVEvictionPlan
from minisgl.eviction.snapkv import SnapKVEvictionPlan


@dataclass(frozen=True)
class StageQEvictionPlan(R1KVEvictionPlan):
    name: str = "stageq"
    budget: int = 1024
    sink_tokens: int = 8
    observation_window: int = 24
    anchor_budget: int = 24
    num_stages: int = 4
    query_ring_read_stage_ids: tuple[int, ...] | None = None
    query_stage_mapping: str = "legacy"
    importance_weight: float = 0.07

    @property
    def query_ring_capacity(self) -> int:
        return self.anchor_budget // self.num_stages

    @property
    def query_ring_num_stages(self) -> int:
        return self.num_stages

    @property
    def query_ring_read_stages(self) -> tuple[int, ...] | None:
        return self.query_ring_read_stage_ids

    def _validate_parameters(self) -> None:
        super()._validate_parameters()
        if self.anchor_budget <= 0:
            raise RuntimeError("StageQ anchor_budget must be positive")
        if self.num_stages <= 0:
            raise RuntimeError("StageQ num_stages must be positive")
        if self.anchor_budget % self.num_stages != 0:
            raise RuntimeError("StageQ anchor_budget must divide evenly across stages")
        _validate_query_ring_read_stage_ids(
            self.query_ring_read_stage_ids,
            self.num_stages,
        )

    def _recent_queries(self, view: LayerEvictionView) -> torch.Tensor:
        q = view.q_observation
        assert q is not None
        if q.shape[0] <= self.anchor_budget:
            return q
        # Stage-Q's observation is already sampled by independent per-stage rings.
        # Do not rank by token position here, or the plan degenerates back into
        # recent-query observation when stages have different ages.
        return q[: self.anchor_budget]


@dataclass(frozen=True)
class StageQSnapKVEvictionPlan(SnapKVEvictionPlan):
    name: str = "stageq-snapkv"
    budget: int = 1024
    observation_window: int = 8
    anchor_budget: int = 24
    num_stages: int = 4
    stage_fusion: str = "flat"
    query_ring_read_stage_ids: tuple[int, ...] | None = None
    query_stage_mapping: str = "legacy"

    @property
    def requires_per_stage_queries(self) -> bool:
        return self.stage_fusion == "max" and self.num_stages > 1

    @property
    def query_ring_capacity(self) -> int:
        return self.anchor_budget // self.num_stages

    @property
    def query_ring_num_stages(self) -> int:
        return self.num_stages

    @property
    def query_ring_read_stages(self) -> tuple[int, ...] | None:
        return self.query_ring_read_stage_ids

    def _validate_stageq_parameters(self) -> None:
        if self.anchor_budget <= 0:
            raise RuntimeError("StageQ-SnapKV anchor_budget must be positive")
        if self.num_stages <= 0:
            raise RuntimeError("StageQ-SnapKV num_stages must be positive")
        if self.anchor_budget % self.num_stages != 0:
            raise RuntimeError("StageQ-SnapKV anchor_budget must divide evenly across stages")
        _validate_query_ring_read_stage_ids(
            self.query_ring_read_stage_ids,
            self.num_stages,
        )

    def select_layer(self, view: LayerEvictionView) -> torch.Tensor:
        self._validate_stageq_parameters()
        if self.stage_fusion != "max" or not view.q_observation_by_stage:
            return super().select_layer(view)
        import math
        from minisgl.eviction.attention_score import project_attention_score_channels
        from minisgl.eviction.base import profile_add, profile_end_cuda, profile_start_cuda
        from minisgl.eviction.snapkv import _identity_indices

        identity = _identity_indices(view)
        if view.physical_cached_len <= self.budget or view.k is None:
            return identity
        non_empty = [q_st for q_st in view.q_observation_by_stage if q_st.numel() > 0]
        if not non_empty:
            return identity
        self._validate_parameters()
        mandatory = self._mandatory_indices(view)
        if mandatory.numel() >= self.budget:
            return mandatory[: self.budget].unsqueeze(0).expand(view.num_kv_heads, -1)
        candidate_indices = self._candidate_indices(view, mandatory)
        if candidate_indices.numel() == 0:
            return mandatory.unsqueeze(0).expand(view.num_kv_heads, -1)

        q_cat = non_empty[0] if len(non_empty) == 1 else torch.cat(non_empty, dim=0)
        q_tot, num_q_heads, head_dim = q_cat.shape
        group_size = num_q_heads // view.num_kv_heads
        topk_count = min(self.budget - mandatory.numel(), candidate_indices.numel())
        q_grouped = q_cat.reshape(q_tot, view.num_kv_heads, group_size, head_dim)

        score_token = profile_start_cuda(view.profile, "snapkv_score_gpu_ms", view.device)
        k_candidates = view.k[candidate_indices].permute(1, 0, 2)
        q_grouped, k_candidates = project_attention_score_channels(
            q_grouped,
            k_candidates,
            self.attention_score_channels,
        )
        logits = torch.einsum("ohgd,hcd->ohgc", q_grouped, k_candidates) / math.sqrt(
            k_candidates.shape[-1]
        )
        if self.query_group_pooling == "max":
            probs = torch.softmax(logits.max(dim=2).values, dim=-1)  # [Q_tot, H_kv, C]
        else:
            probs = torch.softmax(logits, dim=-1).mean(dim=2)  # [Q_tot, H_kv, C]

        if len(non_empty) == 1:
            scores = probs.mean(dim=0)  # [H_kv, C]
        else:
            stage_lens = [int(q.shape[0]) for q in non_empty]
            if len(set(stage_lens)) == 1:
                scores = (
                    probs.view(len(non_empty), stage_lens[0], view.num_kv_heads, -1)
                    .mean(dim=1)
                    .max(dim=0)
                    .values
                )
            else:
                stage_means = [p.mean(dim=0) for p in torch.split(probs, stage_lens, dim=0)]
                scores = torch.stack(stage_means, dim=0).max(dim=0).values
        profile_end_cuda(score_token)
        scores = self._pool_scores_by_head(scores)
        selected = candidate_indices[
            torch.topk(scores, k=topk_count, dim=-1, sorted=False).indices
        ]
        mandatory_by_head = mandatory.unsqueeze(0).expand(view.num_kv_heads, -1)
        return torch.sort(torch.cat([mandatory_by_head, selected], dim=1), dim=1).values

    def _recent_queries(self, view: LayerEvictionView) -> torch.Tensor:
        q = view.q_observation
        assert q is not None
        if q.shape[0] <= self.anchor_budget:
            return q
        return q[: self.anchor_budget]


def _validate_query_ring_read_stage_ids(
    stage_ids: tuple[int, ...] | None,
    num_stages: int,
) -> None:
    if stage_ids is None:
        return
    if len(stage_ids) == 0:
        raise RuntimeError("StageQ query_ring_read_stage_ids must not be empty")
    if len(set(stage_ids)) != len(stage_ids):
        raise RuntimeError("StageQ query_ring_read_stage_ids must not contain duplicates")
    for stage_id in stage_ids:
        if stage_id < 0 or stage_id >= num_stages:
            raise RuntimeError(
                "StageQ query_ring_read_stage_ids must be within configured stages"
            )
