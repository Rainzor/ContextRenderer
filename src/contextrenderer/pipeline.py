"""File inputs and single-device generation for ContextRenderer-H3-FAR-4step."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

DEFAULT_WEIGHTS = Path("weights") / "H3-FAR-4step"


@dataclass(frozen=True)
class ClipInfo:
    frames: int
    aligned_frames: int
    chunks: int
    subjects: int

    def __str__(self) -> str:
        return (
            f"{self.frames} frames at 24 fps, aligned to {self.aligned_frames}, "
            f"{self.chunks} chunks, {self.subjects} subject sheets"
        )


def _example_inputs(folder: Path) -> dict:
    """Resolve a portable example without relying on the current working directory."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing example directory: {folder}")
    inputs = {"proxy": folder / "proxy.mp4", "first": folder / "first.png"}
    prompt, timeline = folder / "prompt.txt", folder / "timeline.json"
    if prompt.is_file() == timeline.is_file():
        raise ValueError(f"Expected exactly one of prompt.txt or timeline.json in {folder}")
    if prompt.is_file():
        inputs["prompt"] = prompt
    else:
        inputs["timeline"] = timeline
    options = folder / "options.json"
    if options.is_file():
        settings = json.loads(options.read_text(encoding="utf-8"))
        if (
            not isinstance(settings, dict)
            or set(settings) - {"semantic", "center_crop"}
            or any(type(value) is not bool for value in settings.values())
        ):
            raise ValueError("options.json only accepts boolean semantic and center_crop")
        inputs.update(settings)
    return inputs


def _prepare(
    config,
    *,
    example=None,
    proxy=None,
    first=None,
    prompt=None,
    timeline=None,
    proxy_note="",
    semantic=False,
    center_crop=False,
):
    from .inference.renderer import read_context, read_proxy

    if example is not None:
        if (
            any(x is not None for x in (proxy, first, prompt, timeline))
            or proxy_note
            or semantic
            or center_crop
        ):
            raise ValueError("Choose an example directory or supply individual clip inputs")
        return _prepare(config, **_example_inputs(Path(example)))
    if proxy is None or first is None:
        raise ValueError("A proxy video and first frame are required")
    if (prompt is None) == (timeline is None):
        raise ValueError("Provide one prompt or one timeline")
    if prompt is not None and not isinstance(prompt, (str, Path)):
        raise TypeError("Use a string for prompt text or a Path for a prompt file")
    plan, frames = read_proxy(Path(proxy), semantic, config=config, center_crop=center_crop)
    first = Path(first)
    context = read_context(
        plan,
        first,
        prompt=prompt if isinstance(prompt, Path) else None,
        timeline=timeline,
        prompt_text=prompt if isinstance(prompt, str) else None,
        proxy_note=proxy_note,
    )
    return plan, frames, context, first, center_crop


class ContextRendererPipeline:
    """Render from local files. Each call loads the models in stages on one GPU.

    Construction and check_inputs need no GPU or weights. A prompt string is
    literal text. Use pathlib.Path for a file, or pass a timeline JSON path.
    """

    def __init__(
        self,
        h3: str | Path = "MiniMax-H3",
        weights: str | Path = DEFAULT_WEIGHTS,
        *,
        device: str = "cuda:0",
    ):
        self.base = Path(h3).resolve() / "Ref2VA"
        self.weights = Path(weights).resolve()
        self.device = device

    @staticmethod
    def check_inputs(**inputs) -> ClipInfo:
        """Validate the same clip inputs as __call__, without loading any models."""
        from .models.adapter import DEFAULT_CONFIG

        plan, _, context, _, _ = _prepare(DEFAULT_CONFIG, **inputs)
        return ClipInfo(plan.total_frames, plan.aligned_frames, plan.chunks, len(context.subject_paths))

    def __call__(
        self,
        *,
        example: str | Path | None = None,
        proxy: str | Path | None = None,
        first: str | Path | None = None,
        prompt: str | Path | None = None,
        timeline: str | Path | None = None,
        seed: int = 0,
        out: str | Path | None = None,
        semantic: bool = False,
        center_crop: bool = False,
        proxy_note: str = "",
    ) -> Path | np.ndarray:
        """Save a new 24 fps MP4 and return its path, or omit out for RGB uint8 frames."""
        from .inference.renderer import render, write_video
        from .models.adapter import check_bundle

        if out is not None:
            out = Path(out)
            if out.suffix.lower() != ".mp4":
                raise ValueError("Output must end in .mp4")
            if out.exists() or out.is_symlink():
                raise FileExistsError(f"Choose a new output file: {out}")
        adapter, config = check_bundle(self.weights)
        plan, frames, context, first, crop = _prepare(
            config,
            example=example,
            proxy=proxy,
            first=first,
            prompt=prompt,
            timeline=timeline,
            proxy_note=proxy_note,
            semantic=semantic,
            center_crop=center_crop,
        )
        result = render(
            self.base, adapter, plan, frames, context, first, seed, self.device, center_crop=crop
        )
        if out is None:
            return result
        write_video(out, result)
        return out
