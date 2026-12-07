from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
from minisgl.core import get_global_ctx
from minisgl.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding
from minisgl.utils import nvtx_annotate

from .base import BaseLLMModel
from .utils import GatedMLP as Qwen3MLP
from .utils import RopeAttn as Qwen3Attn

if TYPE_CHECKING:
    from .config import ModelConfig


class Qwen3DecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        self.self_attn = Qwen3Attn(config, layer_id, has_qk_norm=True)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


class Qwen3Model(BaseOP):
    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        self.layers = OPList(
            [Qwen3DecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self._hidden_size = config.hidden_size
        self._num_layers = config.num_layers
        self._hidden_tap_layers: tuple[int, ...] = ()
        self._hidden_tap_map: dict[int, int] = {}
        self._decode_tap_buf: torch.Tensor | None = None
        self._prefill_tap_out: list[torch.Tensor | None] | None = None

    def enable_hidden_tap(
        self,
        rel_depths: tuple[float, ...] = (0.50, 0.67, 0.75),
        max_decode_bs: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[int, ...]:
        """Enable zero-extra-forward 3-depth post-layer hidden capture (CUDA-Graph safe)."""
        indices = tuple(
            max(0, min(self._num_layers - 1, int(round(d * self._num_layers)) - 1))
            for d in rel_depths
        )
        self._hidden_tap_layers = indices
        self._hidden_tap_map = {layer_id: slot for slot, layer_id in enumerate(indices)}
        if max_decode_bs > 0 and device is not None and dtype is not None:
            self._decode_tap_buf = torch.empty(
                (max_decode_bs, len(indices), self._hidden_size),
                dtype=dtype,
                device=device,
            )
        else:
            self._decode_tap_buf = None
        self._prefill_tap_out = None
        return indices

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        tap_map = self._hidden_tap_map
        if not tap_map:
            for layer in self.layers.op_list:
                x, residual = layer.forward(x, residual)
            return self.norm.forward(x, residual)[0]

        ctx_batch = get_global_ctx().batch
        is_decode_tap = (
            ctx_batch.is_decode
            and self._decode_tap_buf is not None
            and x.shape[0] <= self._decode_tap_buf.shape[0]
        )
        prefill_out: list[torch.Tensor | None] | None = (
            None if is_decode_tap else [None] * len(tap_map)
        )
        for layer_id, layer in enumerate(self.layers.op_list):
            x, residual = layer.forward(x, residual)
            slot = tap_map.get(layer_id)
            if slot is not None:
                assert residual is not None
                if is_decode_tap:
                    assert self._decode_tap_buf is not None
                    torch.add(x, residual, out=self._decode_tap_buf[: x.shape[0], slot])
                else:
                    assert prefill_out is not None
                    prefill_out[slot] = x + residual
        self._prefill_tap_out = prefill_out
        return self.norm.forward(x, residual)[0]


class Qwen3ForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        output = self.model.forward(get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits


__all__ = ["Qwen3ForCausalLM"]
