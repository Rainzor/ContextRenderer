"""Resolve example folders and explicit files into the same clip inputs."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClipInfo:
    frames: int
    aligned_frames: int
    chunks: int
    subjects: int
    fps: int = 24

    def __str__(self) -> str:
        return (
            f"{self.frames} frames at {self.fps} fps, aligned to {self.aligned_frames}, "
            f"{self.chunks} chunks, {self.subjects} subject sheets"
        )


@dataclass(frozen=True)
class ClipInputs:
    proxy: Path
    first: Path
    prompt: str | Path | None
    timeline: Path | None
    proxy_note: str
    semantic: bool
    center_crop: bool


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


def resolve_inputs(
    *,
    example=None,
    proxy=None,
    first=None,
    prompt=None,
    timeline=None,
    proxy_note="",
    semantic=False,
    center_crop=False,
) -> ClipInputs:
    if example is not None:
        if (
            any(x is not None for x in (proxy, first, prompt, timeline))
            or proxy_note
            or semantic
            or center_crop
        ):
            raise ValueError("Choose an example directory or supply individual clip inputs")
        return resolve_inputs(**_example_inputs(Path(example)))
    if proxy is None or first is None:
        raise ValueError("A proxy video and first frame are required")
    if (prompt is None) == (timeline is None):
        raise ValueError("Provide one prompt or one timeline")
    if prompt is not None and not isinstance(prompt, (str, Path)):
        raise TypeError("Use a string for prompt text or a Path for a prompt file")
    return ClipInputs(
        proxy=Path(proxy),
        first=Path(first),
        prompt=prompt,
        timeline=Path(timeline) if timeline is not None else None,
        proxy_note=proxy_note,
        semantic=semantic,
        center_crop=center_crop,
    )
