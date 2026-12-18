"""Video VAE bindings. Only execute the verified official local video module."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _load_local_entry(component_dir: Path, module_filename: str) -> Any:
    digest = hashlib.sha1(str(component_dir).encode("utf-8")).hexdigest()[:16]
    package_name = f"_minimax_h3_local_vae_{digest}"
    module_name = f"{package_name}.{Path(module_filename).stem}"
    if module_name in sys.modules:
        return sys.modules[module_name]

    package = sys.modules.get(package_name)
    if package is None:
        package = types.ModuleType(package_name)
        package.__path__ = [str(component_dir)]
        package.__package__ = package_name
        sys.modules[package_name] = package
    entry_path = (component_dir / module_filename).resolve()
    try:
        entry_path.relative_to(component_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"bundled VAE module escapes its component: {module_filename!r}") from exc
    if not entry_path.is_file():
        raise FileNotFoundError(entry_path)
    spec = importlib.util.spec_from_file_location(module_name, entry_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load bundled VAE module {entry_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _mean_call(vae, function_name: str, argument):
    """Use the posterior mean consistently for videos and individual frames."""
    base = vae.encode_base
    globals_ = base.__func__.__globals__ if hasattr(base, "__func__") else base.__globals__
    distribution = globals_["DiagonalGaussianDistribution"]
    original = distribution.sample

    def _mean(self, generator=None):
        del generator
        return self.mean

    distribution.sample = _mean
    try:
        with torch.inference_mode():
            latent = getattr(vae, function_name)([argument], use_fp16_latent=True)[0]
    finally:
        distribution.sample = original
    if function_name == "encode_videos":
        if latent.ndim == 4:
            latent = latent.unsqueeze(0)
        return latent[0].float().cpu()
    if latent.ndim == 4:
        latent = latent.unsqueeze(0)
    if latent.ndim == 5:
        latent = latent[0]
    if latent.ndim == 3:
        latent = latent.unsqueeze(1)
    return latent.float().cpu()


def load_video_latent_stats(h3_root: Path) -> tuple[list[float], list[float]]:
    config = json.loads((h3_root / "video_vae" / "config.json").read_text())
    mean, std = config.get("latents_mean"), config.get("latents_std")
    if not isinstance(mean, list) or not isinstance(std, list) or len(mean) != 24 or len(std) != 24:
        raise RuntimeError(f"{h3_root} video VAE config is missing the 24-channel latent stats")
    if any(float(value) == 0.0 for value in std):
        raise RuntimeError(f"{h3_root} video VAE latent std contains 0")
    return [float(value) for value in mean], [float(value) for value in std]


def normalize_cached_latent(latent: torch.Tensor, mean, std) -> torch.Tensor:
    if latent.ndim != 4 or latent.shape[0] != 24:
        raise ValueError(f"cached latent must be [24, T, H, W], got {tuple(latent.shape)}")
    if len(mean) != 24 or len(std) != 24:
        raise ValueError("the released latent stats have 24 channels")
    if any(float(value) == 0.0 for value in std):
        raise ValueError("latent std contains 0")
    center = torch.tensor(list(mean), dtype=torch.float32, device=latent.device).view(24, 1, 1, 1)
    scale = torch.tensor(list(std), dtype=torch.float32, device=latent.device).view(24, 1, 1, 1)
    return (latent.float() - center) / scale


def denormalize_cached_latent(latent: torch.Tensor, mean, std) -> torch.Tensor:
    if latent.ndim != 4 or latent.shape[0] != 24:
        raise ValueError(f"DiT latent must be [24, T, H, W], got {tuple(latent.shape)}")
    if len(mean) != 24 or len(std) != 24:
        raise ValueError("the released latent stats have 24 channels")
    if any(float(value) == 0.0 for value in std):
        raise ValueError("latent std contains 0")
    center = torch.tensor(list(mean), dtype=torch.float32, device=latent.device).view(24, 1, 1, 1)
    scale = torch.tensor(list(std), dtype=torch.float32, device=latent.device).view(24, 1, 1, 1)
    return latent.float() * scale + center


def uint8_video(reverted: torch.Tensor, *, frames: int, height: int, width: int) -> np.ndarray:
    image = reverted[0] if reverted.ndim == 5 else reverted
    if image.ndim != 4 or image.shape[0] != 3:
        raise ValueError(f"decoded video must be [3,T,H,W], got {tuple(image.shape)}")
    if image.shape[1] < frames or image.shape[2] < height or image.shape[3] < width:
        raise ValueError(f"decoded {tuple(image.shape)} is smaller than {frames}×{height}×{width}")
    clipped = image[:, :frames, :height, :width]
    return clipped.permute(1, 2, 3, 0).clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()


def decode_dit_latent(
    vae, latent: torch.Tensor, mean, std, *, frames: int, height: int, width: int
) -> np.ndarray:
    raw = denormalize_cached_latent(latent, mean, std).unsqueeze(0)
    device = next(vae.parameters()).device
    with torch.inference_mode():
        decoded = vae.decode_base(raw.to(device))
    reverted = vae.processor.revert_tensor(decoded)
    return uint8_video(reverted, frames=frames, height=height, width=width)


def load_vae(base, device):
    root = base / "video_vae"
    module = _load_local_entry(root, "minimax_h3_video_vae.py")
    vae = module.MiniMaxH3VideoVAE.from_pretrained(str(root))
    # Match the reference VAE weight rounding, with the actual codec run in FP32.
    return vae.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16).float()
