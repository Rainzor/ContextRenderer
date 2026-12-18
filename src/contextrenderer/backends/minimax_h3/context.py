"""Translate a clip or a timeline into the multimodal prompt for each chunk."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from . import FPS
from .adapter import DEFAULT_CONFIG, InferenceConfig
from .layout import GROUP_LATENTS, N_P, ROPE_FRAMES_PER_LATENT, Geometry

ANCHOR_SIZE = (1344, 768)

CONDITION_SIZE = (896, 512)

SHEET_SIZE = (1152, 768)

SHEET_SHORT_SIDE = 768

SHEET_SIZE_MULTIPLE = 32

QWEN_ANCHOR_TOKENS = 1008

QWEN_VIDEO_TOKENS_PER_PAIR = 448

QWEN_SHEET_TOKENS = 864


def sheet_rule_size(width: int, height: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")
    short, long = min(width, height), max(width, height)
    rounded = round(SHEET_SHORT_SIDE * long / short / SHEET_SIZE_MULTIPLE) * SHEET_SIZE_MULTIPLE
    return (rounded, SHEET_SHORT_SIDE) if width >= height else (SHEET_SHORT_SIDE, rounded)


def validate_sheet(width: int, height: int) -> None:
    if sheet_rule_size(width, height) != SHEET_SIZE:
        raise ValueError("Use landscape 3:2 subject sheets")


def qwen_timestamps(frames: list[int], fps: int = FPS) -> str:
    parts = []
    for start, end in zip(frames[0::2], frames[1::2], strict=True):
        parts.append(f"<{(start + end) / 2 / fps:.1f} seconds>")
    return "".join(parts)


@dataclass(frozen=True)
class Element:
    kind: str
    text: str | None = None
    path: str | None = None
    size: tuple[int, int] | None = None
    frames: tuple[int, ...] | None = None
    timestamps: str | None = None
    tokens: int = 0

    def render(self) -> str:
        if self.kind == "image":
            return f"{self.text}: <|vision_start|><|image_pad|>×{self.tokens}<|vision_end|>"
        if self.kind == "video":
            return f"<Video 1>: {self.timestamps}<|vision_start|><|video_pad|>×{self.tokens}<|vision_end|>"
        return self.text or ""


@dataclass
class Segment:
    name: str
    elements: list[Element]

    @property
    def text(self):
        return "\n".join(element.render() for element in self.elements)


@dataclass(frozen=True)
class Presentation:
    segments: tuple[Segment, ...]

    @property
    def document(self):
        return "\n".join(s.text for s in self.segments if s.text)


def global_prompt_text(caption: str) -> str:
    return "\n".join(
        [
            "subject_definitions:",
            "<Picture 1> is the first frame of [Shot 1], held still.",
            "",
            "summary:",
            "[keyframe completion + reference generation] The target video begins from <Picture 1> and follows the "
            "frame-by-frame structure and motion of <Video 1>. " + caption,
            "",
            "retention_analysis:",
            "<Picture 1>: fully_preserved - the composition, subjects, materials, colours and lighting of <Picture 1> are "
            "the target video's first frame.",
            "<Video 1>: attribute_transfer - layout, subject positions and motion, and camera are followed; its rendering "
            "is not shown.",
        ]
    )


@dataclass(frozen=True)
class FramePlan:
    total_frames: int
    aligned_frames: int
    total_latents: int
    chunk_sizes: tuple[int, ...]
    frame_bounds: tuple[int, ...]
    source_indices: tuple[int, ...]
    chunk_sample_frames: tuple[tuple[int, ...], ...]
    config: InferenceConfig
    cap_p: int = N_P

    @property
    def chunks(self) -> int:
        return len(self.chunk_sizes)

    def geometry(self, *, cap_p: int | None = None) -> Geometry:
        return Geometry(
            self.chunk_sizes,
            history_window=self.config.history_window,
            cap_p=int(cap_p if cap_p is not None else self.cap_p),
        )


@dataclass(frozen=True)
class Context:
    condition_mode: str
    documents: tuple[Presentation, ...]
    subject_paths: tuple[str, ...]
    active: tuple[tuple[int, ...], ...]


def plan_frames(
    total_frames: int, *, config: InferenceConfig = DEFAULT_CONFIG,
    cap_p: int = N_P, min_full_chunks: int = 3,
) -> FramePlan:
    if total_frames < 1:
        raise ValueError(f"total_frames must be >= 1, got {total_frames}")
    if min_full_chunks < 1:
        raise ValueError(f"min_full_chunks must be >= 1, got {min_full_chunks}")

    # Full chunks contain complete VAE groups. The codec ends with a 22-frame tail.
    chunk_frames = config.chunk_size // GROUP_LATENTS * sum(ROPE_FRAMES_PER_LATENT)
    full_chunks = max(min_full_chunks, math.ceil(max(0, int(total_frames) - 22) / chunk_frames))
    chunk_sizes = (config.chunk_size,) * full_chunks + (7,)
    aligned_frames = chunk_frames * full_chunks + 22
    bounds = [i * chunk_frames for i in range(full_chunks + 1)] + [aligned_frames]

    raw_idx = list(range(int(total_frames)))
    if len(raw_idx) < aligned_frames:
        raw_idx.extend([raw_idx[-1]] * (aligned_frames - len(raw_idx)))

    sample_frames = []
    for k in range(len(chunk_sizes)):
        start, stop = bounds[k], bounds[k + 1]
        local = (0, 10, 20, 30) if (stop - start) >= 31 else (0, 7, 14, 21)
        sample_frames.append(tuple(start + off for off in local))

    return FramePlan(
        total_frames=int(total_frames),
        aligned_frames=aligned_frames,
        total_latents=sum(chunk_sizes),
        config=config,
        chunk_sizes=chunk_sizes,
        frame_bounds=tuple(bounds),
        source_indices=tuple(raw_idx),
        chunk_sample_frames=tuple(sample_frames),
        cap_p=int(cap_p),
    )


def compile_context(
    stream_plan: FramePlan,
    *,
    anchor_image_path: str,
    prompt: str = "",
    proxy_note: str = "",
    chunk_prompts: Sequence[str] | None = None,
    style: str = "High-fidelity cinematic rendering consistent with the initial reference frame",
    environment: str = "The scene layout and environment shown in the initial frame",
    lighting: str = "Consistent natural and directional lighting matching the initial frame",
    subjects: Sequence[dict] = (),
) -> Context:
    """Bind fixed image and subject spans, then append the current proxy samples and instructions."""
    n_chunks = stream_plan.chunks
    dynamic = bool(subjects or chunk_prompts)
    active = tuple(
        tuple(i for i, r in enumerate(subjects) if k in r.get("active_chunks", range(n_chunks)))
        for k in range(n_chunks)
    )
    anchor_elem = Element(
        "image",
        text="<Picture 1>",
        path=str(anchor_image_path),
        size=ANCHOR_SIZE,
        tokens=QWEN_ANCHOR_TOKENS,
    )
    labels, definitions, sheets = [], [], []
    for i, ref in enumerate(subjects):
        pic, label = f"<Picture {i + 2}>", f"<Subject {i + 1}>"
        role = "the protagonist" if i == 0 else "a subject in the scene"
        desc = " ".join(ref["description"].strip().rstrip(".").split())
        labels.append(label)
        definitions.append(f"{label} identifies {desc}.")
        sheets.append(
            Element("image", text=pic, path=str(ref["path"]), size=SHEET_SIZE, tokens=QWEN_SHEET_TOKENS)
        )
        sheets.append(
            Element(
                "text",
                text=f"{pic} is the character sheet of {label}, {role}: {desc}; the sheet pose is an example.",
            )
        )
    if dynamic:
        world_line = f"world: {style.strip().rstrip('.')}. {environment.strip().rstrip('.')}. {lighting.strip().rstrip('.')}."
        t0_lines = [
            "This is one shot. <Video 1> gives the proxy frames of the part being rendered now, "
            "and character sheets may be given for the subjects in it.",
            "When sources conflict: geometry, camera and motion follow <Video 1>; look follows <Picture 1>; "
            "identity follows the character sheets; events and actions follow the text.",
            world_line,
            "",
            "subject_definitions:",
            "<Picture 1> is the look reference of the whole shot: its materials, colours and lighting hold in every chunk.",
            "<Video 1> is the proxy video: follow its layout, subject positions and motion, and camera, not its rendering.",
        ]
        t0_body = "\n".join(t0_lines)
    else:
        t0_body = "<Video 1> is the control video of this shot, rendered from the same camera as the target video."
    if proxy_note.strip():
        t0_body = (t0_body + "\n\n" if dynamic else "") + proxy_note.strip()
    prefix = (Segment("T0", [anchor_elem, Element("text", text=t0_body)]), Segment("T1", sheets))
    docs = []
    for k in range(n_chunks):
        start_f, stop_f = stream_plan.frame_bounds[k : k + 2]
        local_frames = [f - start_f for f in stream_plan.chunk_sample_frames[k]]
        caption = " ".join((chunk_prompts[k] if chunk_prompts else prompt).split())
        if dynamic:
            opening = (
                "This chunk begins exactly from <Picture 1>."
                if k == 0
                else "This chunk continues the shot; <Picture 1> is not its current frame."
            )
            tag = "[keyframe completion + reference generation]" if k == 0 else "[reference generation]"
            follow = "The chunk follows the frame-by-frame structure and motion of <Video 1>."
            body = (
                caption
                if caption.startswith("<0.000 seconds> to <")
                else (f"<0.000 seconds> to <{(stop_f - start_f) / FPS:.3f} seconds>: {caption}".rstrip())
            )
            retention = [
                "<Picture 1>: partially_preserved - materials, colours and lighting are kept in every chunk.",
                "<Video 1>: attribute_transfer - layout, subject positions and motion, and camera are followed; "
                "its rendering is not shown.",
                *[
                    f"<Picture {i + 2}>: partially_preserved - identity of {labels[i]} is kept; "
                    "the sheet pose is an example."
                    for i in active[k]
                ],
            ]
            p_lines = [
                opening,
                *definitions,
                "",
                "summary:",
                f"{tag} {follow}",
                "",
                "retention_analysis:",
                *retention,
                "",
                "detailed_description:",
                f"[Shot 1] {body}",
                "",
                "overall_soundscape:",
                "N/A",
                "",
                "non_diegetic_music:",
                "N/A",
            ]
            p_str = "\n".join(p_lines)

        else:
            p_str = global_prompt_text(caption)
        samples = Element(
            "video",
            frames=tuple(local_frames),
            timestamps=qwen_timestamps(local_frames),
            tokens=(len(local_frames) // 2) * QWEN_VIDEO_TOKENS_PER_PAIR,
        )
        docs.append(Presentation((*prefix, Segment("P", [samples, Element("text", text=p_str)]))))
    return Context(
        "dynamic" if dynamic else "global_firstframe",
        tuple(docs),
        tuple(str(ref["path"]) for ref in subjects),
        active,
    )
