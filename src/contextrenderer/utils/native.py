"""Load the native Ref2VA format with per-head QKV and swapped SwiGLU halves."""

from __future__ import annotations

import re
from typing import Any

_PREFIX_RENAMES = (
    (re.compile(r"^blocks\.(\d+)\."), r"transformer_blocks.\1."),
    (re.compile(r"^token_refiner\.blocks\.(\d+)\."), r"token_refiner.refiner_blocks.\1."),
    (re.compile(r"^video_patch_proj\."), "proj_in."),
    (re.compile(r"^audio_patch_proj\."), "audio_proj_in."),
    (re.compile(r"^condition_proj\."), "context_embedder."),
    (re.compile(r"^final_layer\.video_out\."), "proj_out."),
    (re.compile(r"^final_layer\.audio_out\."), "audio_proj_out."),
    (re.compile(r"^final_layer\.norm\.weight$"), "norm_out.norm.weight"),
    (re.compile(r"^final_layer\.adaln_proj\.linear\."), "norm_out.linear."),
    (re.compile(r"^time_embedder\.proj_in\."), "time_embedder.linear_1."),
    (re.compile(r"^time_embedder\.proj_out\."), "time_embedder.linear_2."),
)

_SUFFIX_RENAMES = (
    (re.compile(r"\.attn\.out_proj\.weight$"), ".attn.to_out.0.weight"),
    (re.compile(r"\.attn\.q_norm\.weight$"), ".attn.norm_q.weight"),
    (re.compile(r"\.attn\.k_norm\.weight$"), ".attn.norm_k.weight"),
    (re.compile(r"\.mlp\.fc1\.weight$"), ".ff.net.0.proj.weight"),
    (re.compile(r"\.mlp\.fc2\.weight$"), ".ff.net.2.weight"),
)

QKV_KEY = re.compile(r"\.attn\.qkv_proj\.weight$")

DROPPED_KEYS = frozenset({"rope.inv_freq"})

FC1_KEY = re.compile(r"\.ff\.net\.0\.proj\.weight$")


def split_native_qkv(tensor: Any, *, num_heads: int, head_dim: int) -> tuple[Any, Any, Any]:
    rows = num_heads * 3 * head_dim
    if tensor.ndim < 2 or int(tensor.shape[0]) != rows:
        raise ValueError(f"native QKV weight {tuple(tensor.shape)} does not have {rows} rows")
    grouped = tensor.reshape(num_heads, 3, head_dim, *tensor.shape[1:])
    return tuple(
        grouped[:, part].reshape(num_heads * head_dim, *tensor.shape[1:]).contiguous() for part in range(3)
    )


def swap_gate_up(tensor: Any) -> Any:
    import torch

    gate, up = tensor.chunk(2, dim=0)
    return torch.cat([up, gate], dim=0).contiguous()


def map_native_key(name: str) -> tuple[str, ...]:
    renamed = name
    for pattern, replacement in _PREFIX_RENAMES:
        renamed = pattern.sub(replacement, renamed)
    if QKV_KEY.search(renamed):
        base = QKV_KEY.sub(".attn", renamed)
        return (f"{base}.to_q.weight", f"{base}.to_k.weight", f"{base}.to_v.weight")
    for pattern, replacement in _SUFFIX_RENAMES:
        renamed = pattern.sub(replacement, renamed)
    return (renamed,)


def read_shards(component, include=lambda name: True):
    """Iterate exactly the tensors named in a local Hugging Face shard index."""
    import json

    from safetensors import safe_open

    index = json.loads((component / "model.safetensors.index.json").read_text())
    shards = {}
    for key, shard in index["weight_map"].items():
        if include(key):
            shards.setdefault(shard, []).append(key)
    for shard, keys in shards.items():
        with safe_open(component / shard, framework="pt", device="cpu") as f:
            for key in keys:
                yield key, f.get_tensor(key)


def transformer_state(component):
    for key, value in read_shards(component):
        if key in DROPPED_KEYS:
            continue
        names = map_native_key(key)
        if len(names) == 3:
            yield from zip(names, split_native_qkv(value, num_heads=56, head_dim=128), strict=True)
        else:
            yield names[0], swap_gate_up(value) if FC1_KEY.search(names[0]) else value
