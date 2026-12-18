"""One safetensors bundle. Reject unknown tensors and incomplete LoRA pairs."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from . import FPS

BASE = "MiniMaxAI/MiniMax-H3"
REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
FILENAME = "contextrenderer_h3_4step.safetensors"
RANK = 384
_PROFILE = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
STORAGE_DTYPES = {"float32": "F32", "bfloat16": "BF16"}
METADATA = {
    "format": "pt",
    "model": "contextrenderer",
    "version": "3",
    "base_model": BASE,
    "base_revision": REVISION,
    "rank": str(RANK),
    "alpha": str(RANK),
    "steps": str(_PROFILE["sampling_steps_per_chunk"]),
    "shift": str(_PROFILE["shift"]),
    "modification": "ContextRenderer adapters for MiniMax H3, with history projections and a shared output projection.",
}
CONFIG = {
    "model_type": "contextrenderer",
    "format_version": 3,
    "base_model": BASE,
    "base_revision": REVISION,
    "base_component": "Ref2VA/transformer",
    "code": "https://github.com/Rainzor/ContextRenderer",
    "weights": FILENAME,
    "lora_rank": RANK,
    "lora_alpha": RANK,
    "components": ["control", "fewstep", "history", "proj_out"],
    **_PROFILE,
    "fps": FPS,
    "resolution": [1344, 768],
    "proxy_resolution": [896, 512],
}


@dataclass(frozen=True)
class InferenceConfig:
    chunk_size: int
    history_window: tuple[int, int, int]
    sampling_steps_per_chunk: int
    sigmas: tuple[float, ...]

    @classmethod
    def from_dict(cls, values):
        if len(values["sigmas"]) != values["sampling_steps_per_chunk"] + 1:
            raise ValueError("Sampling steps do not match the noise schedule")
        return cls(
            chunk_size=values["chunk_size"],
            history_window=tuple(values["history_window"]),
            sampling_steps_per_chunk=values["sampling_steps_per_chunk"],
            sigmas=tuple(values["sigmas"]),
        )


DEFAULT_CONFIG = InferenceConfig.from_dict(_PROFILE)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def targets():
    """The same six linear maps per block in both adapters, as (output, input)."""
    specs = {
        "attn.to_q": (7168, 5376),
        "attn.to_k": (7168, 5376),
        "attn.to_v": (7168, 5376),
        "attn.to_out.0": (5376, 7168),
        "ff.net.0.proj": (28672, 5376),
        "ff.net.2": (5376, 14336),
    }
    for blocks, count in (("token_refiner.refiner_blocks", 2), ("transformer_blocks", 50)):
        for i in range(count):
            for name, shape in specs.items():
                yield f"{blocks}.{i}.{name}", shape


def shapes():
    expected = {}
    for name, (out_size, in_size) in targets():
        for prefix in ("control", "fewstep"):
            expected[f"{prefix}.{name}.lora_A.weight"] = (RANK, in_size)
            expected[f"{prefix}.{name}.lora_B.weight"] = (out_size, RANK)
    for kind, width in (("tgt_mid", 1920), ("tgt_long", 7680)):
        expected[f"history.{kind}.weight"] = (5376, width)
        expected[f"history.{kind}.bias"] = (5376,)
    expected["proj_out.weight"] = (96, 5376)
    expected["proj_out.bias"] = (96,)
    return expected


def check_header(handle, dtype=None):
    expected = shapes()
    metadata = handle.metadata() or {}
    stored = metadata.get("dtype")
    if stored not in STORAGE_DTYPES or (dtype is not None and stored != dtype):
        raise ValueError("Unexpected adapter storage dtype")
    if metadata != dict(METADATA, dtype=stored) or set(handle.keys()) != set(expected):
        raise ValueError("Wrong adapter format or incomplete tensor set")
    for key, shape in expected.items():
        s = handle.get_slice(key)
        if tuple(s.get_shape()) != shape or s.get_dtype() != STORAGE_DTYPES[stored]:
            raise ValueError(f"Unexpected shape or dtype for {key}")


def read_config(folder):
    config = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Unsupported config.json")
    digest = config.pop("sha256", None)
    dtype = config.pop("dtype", None)
    # Earlier bundles used the same layout without naming the two fields.
    if "chunk_size" not in config and "history_window" not in config:
        config.update(
            chunk_size=DEFAULT_CONFIG.chunk_size, history_window=list(DEFAULT_CONFIG.history_window)
        )
    # Match JSON types as well as values (e.g. true is not a group count).
    if json.dumps(config, sort_keys=True) != json.dumps(CONFIG, sort_keys=True):
        raise ValueError("Unsupported config.json for this release")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Missing or invalid adapter SHA-256")
    if not isinstance(dtype, str) or dtype not in STORAGE_DTYPES:
        raise ValueError("Unexpected adapter storage dtype")
    return InferenceConfig.from_dict(config), dtype, digest


def check_bundle(folder):
    folder = Path(folder)
    settings, dtype, digest = read_config(folder)
    path = folder / FILENAME
    with safe_open(path, framework="pt", device="cpu") as f:
        check_header(f, dtype)
    if sha256(path) != digest:
        raise ValueError("Adapter SHA-256 mismatch")
    return path, settings


@torch.no_grad()
def merge_linear(weight, pairs):
    """Accumulate both unit-scale deltas in FP32 and round the result once."""
    delta = torch.zeros_like(weight, dtype=torch.float32)
    for down, up in pairs:
        delta += up.float() @ down.float()
    weight.copy_((weight.float() + delta).to(weight.dtype))


def apply_adapter(model, path):
    with safe_open(path, framework="pt", device="cpu") as f:
        check_header(f)
        for name, shape in targets():
            weight = model.get_submodule(name).weight
            if tuple(weight.shape) != shape:
                raise ValueError(f"Incompatible Ref2VA layer {name}")
            merge_linear(
                weight,
                [
                    (f.get_tensor(f"{p}.{name}.lora_A.weight"), f.get_tensor(f"{p}.{name}.lora_B.weight"))
                    for p in ("control", "fewstep")
                ],
            )
        for prefix, layer in (("history.", model.compression), ("proj_out.", model.proj_out)):
            layer.load_state_dict(
                {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}, strict=True
            )
