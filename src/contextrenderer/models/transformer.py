"""Ref2VA with chunk-wise attention and projected history.
Adapted from diffusers and SolarRenderer. See NOTICE for attribution.
"""

import torch
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3Transformer3DModel,
    _apply_rotary_emb,
)

from .adapter import apply_adapter
from .attention import segment_attention
from ..inference.layout import TargetHistoryProjections
from ..utils.native import transformer_state


class ChunkAttention:
    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        dims = (attn.heads, -1)
        q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, dims))
        k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, dims))
        v = attn.to_v(hidden_states).unflatten(-1, dims)
        if rotary_emb is not None:
            q = _apply_rotary_emb(q, *rotary_emb)
            k = _apply_rotary_emb(k, *rotary_emb)
        x = segment_attention(q, k, v, attention_mask)
        return attn.to_out[1](attn.to_out[0](x.flatten(2, 3).type_as(q)))


class Renderer(MiniMaxH3Transformer3DModel):
    def configure(self):
        for block in [*self.token_refiner.refiner_blocks, *self.transformer_blocks]:
            block.attn.set_processor(ChunkAttention())
        self.compression = TargetHistoryProjections(
            self.proj_in.out_features, self.proj_in.in_features
        ).float()

    def forward(
        self,
        *,
        hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        text_indices,
        attention_mask,
        refiner_mask,
        compression_groups,
        compression_rows,
        audio_hidden_states,
        audio_indices,
    ):
        if audio_indices.numel() or audio_hidden_states.numel():
            raise ValueError("Only video rendering is supported")
        video = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        if compression_groups.keys() != compression_rows.keys():
            raise ValueError("Mismatched history groups")
        for key, value in self.compression(compression_groups).items():
            video.index_copy_(1, compression_rows[key], value.unsqueeze(0).to(video.dtype))

        text = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        for block in self.token_refiner.refiner_blocks:
            text = text + block.attn(block.norm1(text), None, refiner_mask)
            text = text + block.ff(block.norm2(text))
        text = self.token_refiner.final_norm(text)
        x = text.new_zeros((text.shape[0], position_ids.shape[0], text.shape[-1]))
        x.index_copy_(1, text_indices, text)
        x.index_copy_(1, video_indices, video.to(text.dtype))

        temb = self.time_embedder(self.time_proj(timestep).to(self.time_embedder.linear_1.weight.dtype))
        rotary = self.rope(position_ids)
        modulation = timestep_indices * 3 + token_tags
        for block in self.transformer_blocks:
            x = block(x, temb, modulation, rotary, attention_mask)
        x = self.norm_out(x, temb, timestep_indices).index_select(1, video_indices)
        return self.proj_out(x.to(self.proj_out.weight.dtype))


def load_renderer(base, adapter, device):
    """Read Ref2VA on CPU, apply the two deltas, then transfer only the renderer."""
    with torch.device("meta"):
        model = Renderer()
    model.load_state_dict(dict(transformer_state(base / "transformer")), strict=True, assign=True)
    model.to(dtype=torch.bfloat16)
    for name in model._keep_in_fp32_modules:
        model.get_submodule(name).float()
    model.rope = MiniMaxH3RotaryPosEmbed()
    model.configure()
    apply_adapter(model, adapter)
    return model.requires_grad_(False).eval().to(device)
