"""File inputs and single-device generation for ContextRenderer-H3-FAR-4step."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .backends.registry import get_backend
from .context.inputs import ClipInfo, resolve_inputs

if TYPE_CHECKING:
    import numpy as np

DEFAULT_WEIGHTS = Path("weights") / "H3-FAR-4step"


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
        self.base = get_backend().base_path(Path(h3).resolve())
        self.weights = Path(weights).resolve()
        self.device = device

    @staticmethod
    def check_inputs(**inputs) -> ClipInfo:
        """Validate the same clip inputs as __call__, without loading any models."""
        return get_backend().check_inputs(resolve_inputs(**inputs))

    def check_models(self) -> Path:
        """Verify the base and adapter files on CPU and return the adapter path."""
        return get_backend().check_models(self.base, self.weights)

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
        from .utils.video import write_video

        if out is not None:
            out = Path(out)
            if out.suffix.lower() != ".mp4":
                raise ValueError("Output must end in .mp4")
            if out.exists() or out.is_symlink():
                raise FileExistsError(f"Choose a new output file: {out}")
        clip = resolve_inputs(
            example=example,
            proxy=proxy,
            first=first,
            prompt=prompt,
            timeline=timeline,
            proxy_note=proxy_note,
            semantic=semantic,
            center_crop=center_crop,
        )
        backend = get_backend()
        result = backend.render(self.base, self.weights, clip, seed=seed, device=self.device)
        if out is None:
            return result
        write_video(out, result, fps=backend.FPS, comment=backend.VIDEO_COMMENT)
        return out
