"""Bind portable clip inputs to the MiniMax H3 frame plan and renderer."""

from pathlib import Path

from ...context.inputs import ClipInfo, ClipInputs
from . import FPS

VIDEO_COMMENT = "AI-generated video by ContextRenderer with MiniMax H3"


def base_path(root: Path) -> Path:
    return root / "Ref2VA"


def check_models(base: Path, weights: Path) -> Path:
    from .adapter import check_bundle
    from .base import verify_base

    verify_base(base)
    adapter, _ = check_bundle(weights)
    return adapter


def prepare(clip: ClipInputs, config):
    import numpy as np

    from ...context.timeline import read_prompts
    from ...utils.video import read_frames
    from .context import CONDITION_SIZE, compile_context, plan_frames, validate_sheet

    frames = read_frames(
        clip.proxy, size=CONDITION_SIZE, fps=FPS, nearest=clip.semantic, center_crop=clip.center_crop
    )
    plan = plan_frames(len(frames), config=config)
    prompts = read_prompts(clip, plan.chunks, max_subjects=4, validate_sheet=validate_sheet)
    context = compile_context(
        plan, anchor_image_path=str(clip.first.resolve()), proxy_note=clip.proxy_note, **prompts
    )
    return plan, np.stack([frames[i] for i in plan.source_indices]), context


def check_inputs(clip: ClipInputs) -> ClipInfo:
    from .adapter import DEFAULT_CONFIG

    plan, _, context = prepare(clip, DEFAULT_CONFIG)
    return ClipInfo(plan.total_frames, plan.aligned_frames, plan.chunks, len(context.subject_paths), FPS)


def render(base: Path, weights: Path, clip: ClipInputs, *, seed: int, device: str):
    from .adapter import check_bundle
    from .inference import render as render_clip

    adapter, config = check_bundle(weights)
    plan, frames, context = prepare(clip, config)
    return render_clip(
        base, adapter, plan, frames, context, clip.first, seed, device, center_crop=clip.center_crop
    )
