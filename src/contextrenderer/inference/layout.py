"""Pack per-chunk text, reference, proxy and output tokens on a shared position grid.
Geometry and patch packing adapted from SolarRenderer (Apache-2.0).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from ..models.attention import H3SegmentPlan, merge_spans

# The native temporal codec maps each group of 17 frames to five latents.
ROPE_FRAME_RESCALE = 5.0 / 3.0
ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)


def spatial_position_axis(dim: int, patch: int, sqrt_area: float) -> np.ndarray:
    if dim <= 0 or patch <= 0 or dim % patch:
        raise ValueError(f"dim={dim} must be positive and divisible by patch={patch}")
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return np.linspace(left, left + ratio, dim // patch, endpoint=False) * 32


def frame_position_grid(
    latent_height: int,
    latent_width: int,
    patch_h: int = 2,
    patch_w: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    sqrt_area = math.sqrt(latent_height * latent_width)
    height_grid = spatial_position_axis(latent_height, patch_h, sqrt_area)
    width_grid = spatial_position_axis(latent_width, patch_w, sqrt_area)
    grid_h, grid_w = np.meshgrid(height_grid, width_grid, indexing="ij")
    return np.stack((grid_h.reshape(-1), grid_w.reshape(-1)), axis=-1), width_grid


def temporal_position_grid(num_latent_frames: int, origin: float = 0.0) -> np.ndarray:
    if num_latent_frames < 0:
        raise ValueError(f"num_latent_frames must be non-negative, got {num_latent_frames}")
    spans = np.asarray(
        [
            ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[index % len(ROPE_FRAMES_PER_LATENT)]
            for index in range(num_latent_frames)
        ],
        dtype=np.float64,
    )
    if num_latent_frames == 0:
        return spans
    result = np.empty(num_latent_frames, dtype=np.float64)
    result[0] = float(origin)
    if num_latent_frames > 1:
        result[1:] = float(origin) + np.cumsum(spans[:-1])
    return result


VIDEO_TAG = 0

TEXT_TAG = 1


def patchify_video(latents: object, patch_size: tuple[int, int, int] = (1, 2, 2)) -> object:
    is_torch = type(latents).__module__.startswith("torch")
    if is_torch:
        import torch

        if not isinstance(latents, torch.Tensor):
            raise TypeError("unrecognized torch-like latent value")
        values = latents
    else:
        values = np.asarray(latents)
    if values.ndim != 5:
        raise ValueError(f"latents must be [B,C,T,H,W], got {values.shape}")
    patch_t, patch_h, patch_w = patch_size
    batch, channels, frames, height, width = values.shape
    if frames % patch_t or height % patch_h or width % patch_w:
        raise ValueError(f"latents shape {values.shape} is not divisible by {patch_size}")
    rows = values.reshape(
        batch,
        channels,
        frames // patch_t,
        patch_t,
        height // patch_h,
        patch_h,
        width // patch_w,
        patch_w,
    )
    if is_torch:
        rows = rows.permute(0, 2, 4, 6, 1, 3, 5, 7)
        return rows.reshape(batch, -1, channels * patch_t * patch_h * patch_w).contiguous()
    rows = rows.transpose(0, 2, 4, 6, 1, 3, 5, 7)
    return np.ascontiguousarray(rows.reshape(batch, -1, channels * patch_t * patch_h * patch_w))


def unpatchify_video(
    rows: object,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    *,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    channels: int | None = None,
) -> object:
    is_torch = type(rows).__module__.startswith("torch")
    if is_torch:
        import torch

        if not isinstance(rows, torch.Tensor):
            raise TypeError("unrecognized torch-like row value")
        values = rows
    else:
        values = np.asarray(rows)
    if values.ndim != 3:
        raise ValueError(f"rows must be [B,N,D], got {values.shape}")
    patch_t, patch_h, patch_w = patch_size
    if num_latent_frames % patch_t or latent_height % patch_h or latent_width % patch_w:
        raise ValueError("requested latent grid is not divisible by patch_size")
    patch_volume = patch_t * patch_h * patch_w
    if channels is None:
        if values.shape[-1] % patch_volume:
            raise ValueError("row width is not divisible by patch volume")
        channels = values.shape[-1] // patch_volume
    expected_rows = (num_latent_frames // patch_t) * (latent_height // patch_h) * (latent_width // patch_w)
    if values.shape[1:] != (expected_rows, channels * patch_volume):
        raise ValueError(
            f"rows shape {values.shape} does not match expected "
            f"N={expected_rows}, D={channels * patch_volume}"
        )
    batch = values.shape[0]
    latents = values.reshape(
        batch,
        num_latent_frames // patch_t,
        latent_height // patch_h,
        latent_width // patch_w,
        channels,
        patch_t,
        patch_h,
        patch_w,
    )
    if is_torch:
        latents = latents.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return latents.reshape(batch, channels, num_latent_frames, latent_height, latent_width).contiguous()
    latents = latents.transpose(0, 4, 1, 5, 2, 6, 3, 7)
    return np.ascontiguousarray(
        latents.reshape(batch, channels, num_latent_frames, latent_height, latent_width)
    )


CONDITION_TIME = 0.999

PATCH_DIM = 96


def group_patch_tokens(tokens: torch.Tensor, kernel: tuple[int, int, int]) -> torch.Tensor:
    if tokens.ndim != 4:
        raise ValueError(f"tokens must be [T, H, W, D], got {tuple(tokens.shape)}")
    kt, kh, kw = kernel
    t, h, w, d = tokens.shape
    if t % kt:
        raise ValueError(f"{t} history latents do not divide the temporal kernel {kt}")
    pad_h, pad_w = (-h) % kh, (-w) % kw
    if pad_h or pad_w:
        tokens = torch.cat([tokens, tokens[:, -1:].expand(t, pad_h, w, d)], dim=1) if pad_h else tokens
        if pad_w:
            tokens = torch.cat([tokens, tokens[:, :, -1:].expand(t, tokens.shape[1], pad_w, d)], dim=2)
        t, h, w, d = tokens.shape
    grouped = tokens.reshape(t // kt, kt, h // kh, kh, w // kw, kw, d)
    grouped = grouped.permute(0, 2, 4, 1, 3, 5, 6)
    return grouped.reshape(-1, kt * kh * kw * d)


def _group_tokens(tokens: np.ndarray, kernel: tuple[int, int, int]) -> np.ndarray:
    kt, kh, kw = kernel
    t, h, w, d = tokens.shape
    if t % kt or h % kh or w % kw:
        raise ValueError(f"token grid {tokens.shape} not divisible by kernel {kernel}")
    grouped = tokens.reshape(t // kt, kt, h // kh, kh, w // kw, kw, d)
    grouped = grouped.transpose(0, 2, 4, 1, 3, 5, 6)
    return grouped.reshape(t // kt, h // kh, w // kw, kt * kh * kw * d)


TARGET_LATENT_HW = (48, 84)

CONDITION_LATENT_HW = (32, 56)

SHEET_LATENT_HW = (48, 72)

TARGET_ROWS = 1008


def _target_step() -> float:
    height, width = TARGET_LATENT_HW
    axis = spatial_position_axis(height, 2, math.sqrt(height * width))
    return float(axis[1] - axis[0])


def _mean_positions(volume: np.ndarray, kernel: tuple[int, int, int]) -> np.ndarray:
    pad = (-volume.shape[2]) % kernel[2]
    if pad:
        volume = np.pad(volume, ((0, 0), (0, 0), (0, pad), (0, 0)), mode="edge")
    grouped = _group_tokens(volume, kernel)
    count = kernel[0] * kernel[1] * kernel[2]
    coords = grouped.reshape(-1, count, 3)
    return coords.mean(axis=1)


def _volume(times: np.ndarray, latent_hw: tuple[int, int], shift: float) -> np.ndarray:
    height, width = latent_hw[0] // 2, latent_hw[1] // 2
    spatial, _width = frame_position_grid(*latent_hw)
    spatial = spatial.reshape(height, width, 2).astype(np.float64)
    if shift:
        spatial = spatial + shift
    volume = np.zeros((len(times), height, width, 3), dtype=np.float64)
    volume[:, :, :, 0] = np.asarray(times, dtype=np.float64)[:, None, None]
    volume[:, :, :, 1:] = spatial
    return volume


N_SHEET = 1024

N_P = 1344

TEXT_TIME = 1.0


@lru_cache(maxsize=1)
def _spatial() -> dict[str, np.ndarray]:
    z, _ = frame_position_grid(*TARGET_LATENT_HW)
    c, _ = frame_position_grid(*CONDITION_LATENT_HW)
    o, _ = frame_position_grid(*SHEET_LATENT_HW)
    return {"z": np.asarray(z), "c": np.asarray(c) + 0.25 * _target_step(), "sheet": np.asarray(o)}


def _text_block(times: np.ndarray) -> np.ndarray:
    block = np.zeros((times.shape[0], 3), dtype=np.float64)
    block[:, 0] = times
    return block


def _video_block(time: float, spatial: np.ndarray) -> np.ndarray:
    block = np.zeros((spatial.shape[0], 3), dtype=np.float64)
    block[:, 0] = time
    block[:, 1:] = spatial
    return block


GROUP_LATENTS = 5


def _tokens(latents: torch.Tensor, ids: list[int]) -> torch.Tensor:
    chosen = latents[:, ids]
    channels, time, height, width = chosen.shape
    patches = chosen.reshape(channels, time, height // 2, 2, width // 2, 2)
    return patches.permute(1, 2, 4, 0, 3, 5).reshape(time, height // 2, width // 2, channels * 4)


LONG_KERNEL = (5, 4, 4)

MID_KERNEL = (5, 2, 2)

TARGET_HISTORY_KINDS = ("tgt_mid", "tgt_long")

_KERNEL_OF = {"mid": MID_KERNEL, "long": LONG_KERNEL}


@dataclass(frozen=True)
class HistorySlot:
    kind: str
    group: int
    latents: tuple[int, ...]


def history_slots(start: int, window: tuple[int, int, int]) -> tuple[HistorySlot, ...]:
    """Assign groups from newest to oldest, then pack them in chronological order."""
    end = start // GROUP_LATENTS
    slots = []
    for kind, count in zip(("recent", "mid", "long"), window, strict=True):
        begin = max(0, end - count)
        for group in reversed(range(begin, end)):
            first = group * GROUP_LATENTS
            slots.append(HistorySlot(kind, group, tuple(range(first, first + GROUP_LATENTS))))
        end = begin
    return tuple(reversed(slots))


def compress_side(
    latents: torch.Tensor, slots: tuple[HistorySlot, ...]
) -> list[tuple[str, torch.Tensor]]:
    out = []
    for slot in slots:
        out.append(
            (
                f"tgt_{slot.kind}",
                group_patch_tokens(_tokens(latents, list(slot.latents)), _KERNEL_OF[slot.kind]),
            )
        )
    return out


class TargetHistoryProjections(torch.nn.Module):
    def __init__(self, dim: int, patch_dim: int = PATCH_DIM):
        super().__init__()
        self.dim, self.patch_dim = dim, patch_dim
        self.kinds = TARGET_HISTORY_KINDS
        for kind, (kt, kh, kw) in (("tgt_mid", MID_KERNEL), ("tgt_long", LONG_KERNEL)):
            setattr(self, kind, torch.nn.Linear(patch_dim * kt * kh * kw, dim))

    def forward(self, groups: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        unknown = set(groups) - set(self.kinds)
        if unknown:
            raise ValueError(f"unknown history projection groups {sorted(unknown)}")
        return {
            kind: getattr(self, kind)(value.to(getattr(self, kind).weight.dtype))
            for kind, value in groups.items()
        }

    def group_width(self, kind: str) -> int:
        kt, kh, kw = {"tgt_mid": MID_KERNEL, "tgt_long": LONG_KERNEL}[kind]
        return self.patch_dim * kt * kh * kw


@dataclass(frozen=True)
class Geometry:
    chunk_sizes: tuple[int, ...]
    history_window: tuple[int, int, int]
    cap_p: int = N_P

    def __post_init__(self) -> None:
        if self.history_window[0] != 1:
            raise ValueError("Expected one recent history group")
        sizes = tuple(int(size) for size in self.chunk_sizes)
        if not sizes or any(size < 1 for size in sizes):
            raise ValueError(f"invalid chunk sizes {self.chunk_sizes}")
        starts = np.cumsum((0,) + sizes[:-1])
        if any(int(start) % GROUP_LATENTS for start in starts):
            raise ValueError(f"every chunk must open on a {GROUP_LATENTS}-latent VAE group, got {sizes}")

    @property
    def chunks(self) -> int:
        return len(self.chunk_sizes)

    @property
    def latents(self) -> int:
        return int(sum(self.chunk_sizes))

    def spans(self) -> tuple[tuple[int, int], ...]:
        out, start = [], 0
        for size in self.chunk_sizes:
            out.append((start, start + int(size)))
            start += int(size)
        return tuple(out)


@dataclass(frozen=True)
class TextLayout:
    t0: int
    t1: int
    p: tuple[int, ...]
    t1_sheets: tuple[tuple[int, int], ...] = ()

    @property
    def total(self) -> int:
        return int(self.t0 + self.t1 + sum(self.p))


def _chunk_of(slot: HistorySlot, spans) -> int:
    first_latent = slot.latents[0]
    for chunk, (first, last) in enumerate(spans):
        if first <= first_latent < last:
            return chunk
    raise ValueError(f"history group {slot.group} latents {slot.latents} are outside the stream")


@dataclass(frozen=True)
class Chunk:
    positions: np.ndarray
    row_time: np.ndarray
    groups: dict[str, tuple[int, int]]
    plan: H3SegmentPlan
    refiner_plan: H3SegmentPlan
    text_rows: int
    k: int
    slots: tuple[HistorySlot, ...]

    @property
    def length(self) -> int:
        return int(self.positions.shape[0])


def _history_positions(z_t: np.ndarray, hw: tuple[int, int], slot: HistorySlot) -> np.ndarray:
    return _mean_positions(_volume(np.asarray(z_t)[list(slot.latents)], hw, 0.0), _KERNEL_OF[slot.kind])


def forward_inputs(packed: dict) -> dict:
    names = (
        "hidden_states",
        "audio_hidden_states",
        "encoder_hidden_states",
        "timestep",
        "timestep_indices",
        "token_tags",
        "position_ids",
        "video_indices",
        "audio_indices",
        "text_indices",
        "attention_mask",
        "refiner_mask",
        "compression_groups",
        "compression_rows",
    )
    return {name: packed[name] for name in names}


def resolve_effective_cap_p(
    text: TextLayout, requested_cap_p: int = N_P, *, auto_widen: bool = True
) -> int:
    max_p = max((int(x) for x in text.p), default=0)
    if max_p <= requested_cap_p:
        return int(requested_cap_p)
    if not auto_widen:
        raise ValueError(f"P lengths {text.p} exceed cap_p={requested_cap_p}")
    return max(2048, ((max_p + 255) // 256) * 256)


def _slot_origin(t0_len: int, n_slots: int, cap_sheet: int, cap_p: int) -> tuple[int, float]:
    end = int(t0_len) + int(n_slots) * int(cap_sheet) + int(cap_p)
    return end, float(end + int(n_slots))


def build_chunk(
    text: TextLayout,
    *,
    k: int,
    geometry: Geometry,
    active: Sequence[Sequence[int]],
    n_vae_sheet: int,
    cleanliness: float = 0.5,
    cap_sheet: int = N_SHEET,
) -> tuple[Chunk, tuple[int, ...]]:
    if k not in range(geometry.chunks):
        raise ValueError(f"chunk k must be in 0..{geometry.chunks - 1}, got {k}")

    spans = geometry.spans()
    t1_lengths = tuple(int(stop - start) for start, stop in text.t1_sheets)
    if sum(t1_lengths) != int(text.t1):
        raise ValueError(f"T1 sheet spans {text.t1_sheets} do not cover text.t1={text.t1}")
    n_qwen_sheet = len(t1_lengths)
    n_slots = max(n_qwen_sheet, int(n_vae_sheet))
    if any(length > cap_sheet for length in t1_lengths):
        raise ValueError(f"T1 lengths {t1_lengths} exceed cap_sheet={cap_sheet}")
    if any(int(length) > geometry.cap_p for length in text.p):
        raise ValueError(f"P lengths {text.p} exceed cap_p={geometry.cap_p}")

    end, origin = _slot_origin(text.t0, n_slots, cap_sheet, geometry.cap_p)
    space = _spatial()
    first_lat, last_lat = spans[k]
    slots = history_slots(first_lat, geometry.history_window)
    comp = slots[:-1]
    recent = slots[-1] if slots else None
    z_t = temporal_position_grid(geometry.latents, origin=origin)
    history_entries_meta = [(s, f"zh_{idx}") for idx, s in enumerate(comp)]
    if recent is not None:
        history_entries_meta.append((recent, "zh_recent"))
    history_own_chunks = [_chunk_of(s, spans) for s, _ in history_entries_meta]

    needed_p = list(range(k + 1))
    blocks: list[tuple[str, np.ndarray, np.ndarray]] = []

    def add(name: str, positions: np.ndarray, time_val) -> None:
        blocks.append(
            (
                name,
                positions,
                np.broadcast_to(np.asarray(time_val, dtype=np.float64), (positions.shape[0],)).copy(),
            )
        )

    add("t0", _text_block(np.arange(text.t0, dtype=np.float64)), TEXT_TIME)
    for i in range(n_qwen_sheet):
        stop_t = text.t0 + (i + 1) * cap_sheet
        add(f"t1_{i}", _text_block(np.arange(stop_t - t1_lengths[i], stop_t, dtype=np.float64)), TEXT_TIME)
    for j in needed_p:
        p_len = int(text.p[j])
        add(f"p_{j}", _text_block(np.arange(end - p_len, end, dtype=np.float64)), TEXT_TIME)
    text_rows = sum(b[1].shape[0] for b in blocks)

    for i in range(int(n_vae_sheet)):
        add(f"reference_{i}", _video_block(float(end + i), space["sheet"]), CONDITION_TIME)
    if k > 0:
        add("z0", _video_block(float(z_t[0]), space["z"]), 1.0)
    for idx, slot in enumerate(comp):
        add(f"zh_{idx}", _history_positions(z_t, TARGET_LATENT_HW, slot), CONDITION_TIME)
    if recent is not None:
        add(
            "zh_recent",
            np.concatenate([_video_block(z_t[m], space["z"]) for m in recent.latents]),
            CONDITION_TIME,
        )
    add(
        f"cond_{k}",
        np.concatenate([_video_block(z_t[m], space["c"]) for m in range(first_lat, last_lat)]),
        CONDITION_TIME,
    )
    times = np.concatenate(
        [
            np.full(TARGET_ROWS, 1.0 if k == 0 and m == 0 else float(cleanliness), dtype=np.float64)
            for m in range(first_lat, last_lat)
        ]
    )
    add(
        f"zn_{k}",
        np.concatenate([_video_block(z_t[m], space["z"]) for m in range(first_lat, last_lat)]),
        times,
    )

    positions = np.concatenate([b[1] for b in blocks])
    row_time = np.concatenate([b[2] for b in blocks])
    groups: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, block, _ in blocks:
        groups[name] = (cursor, cursor + block.shape[0])
        cursor += block.shape[0]
    groups["qwen"] = (0, text_rows)
    if n_vae_sheet > 0:
        groups["reference"] = (groups["reference_0"][0], groups[f"reference_{n_vae_sheet - 1}"][1])

    def _chunk_reads(j: int) -> list[tuple[int, int]]:
        r = [groups["t0"], groups[f"p_{j}"]]
        for i in active[j]:
            if f"t1_{i}" in groups:
                r.append(groups[f"t1_{i}"])
        for i in active[j]:
            if f"reference_{i}" in groups:
                r.append(groups[f"reference_{i}"])
        return r

    ref_segs = [(*groups["t0"], merge_spans([groups["t0"]]))]
    for i in range(n_qwen_sheet):
        ref_segs.append((*groups[f"t1_{i}"], merge_spans([groups["t0"], groups[f"t1_{i}"]])))
    for j in needed_p:
        p_reads = [groups["t0"], groups[f"p_{j}"]] + [
            groups[f"t1_{i}"] for i in active[j] if f"t1_{i}" in groups
        ]
        ref_segs.append((*groups[f"p_{j}"], merge_spans(p_reads)))
    refiner_plan = H3SegmentPlan(segments=tuple(ref_segs), sequence_length=int(text_rows))

    dit_segs = list(ref_segs)
    for i in range(int(n_vae_sheet)):
        reference_reads = [groups["t0"], groups[f"reference_{i}"]]
        if f"t1_{i}" in groups:
            reference_reads.append(groups[f"t1_{i}"])
        dit_segs.append((*groups[f"reference_{i}"], merge_spans(reference_reads)))
    if k > 0:
        dit_segs.append((*groups["z0"], merge_spans(_chunk_reads(0) + [groups["z0"]])))
    anchor_grp = [groups["z0"]] if k > 0 else []
    for pos, (_slot, name) in enumerate(history_entries_meta):
        own_c = history_own_chunks[pos]
        h_reads = (
            _chunk_reads(own_c)
            + anchor_grp
            + [
                groups[other_name]
                for other_c, (_s, other_name) in zip(
                    history_own_chunks[: pos + 1], history_entries_meta[: pos + 1], strict=True
                )
                if other_c <= own_c
            ]
        )
        dit_segs.append((*groups[name], merge_spans(h_reads)))
    cond_grp = [groups[f"cond_{k}"]]
    dit_segs.append((*groups[f"cond_{k}"], merge_spans(_chunk_reads(k) + [groups[f"cond_{k}"]])))
    zn_reads = (
        _chunk_reads(k)
        + cond_grp
        + anchor_grp
        + [groups[name] for _s, name in history_entries_meta]
        + [groups[f"zn_{k}"]]
    )
    dit_segs.append((*groups[f"zn_{k}"], merge_spans(zn_reads)))
    dit_plan = H3SegmentPlan(segments=tuple(dit_segs), sequence_length=int(positions.shape[0]))

    doc = Chunk(
        positions=positions,
        row_time=row_time,
        groups=groups,
        plan=dit_plan,
        refiner_plan=refiner_plan,
        text_rows=text_rows,
        k=k,
        slots=slots,
    )
    return doc, tuple(needed_p)


def pack_chunk(
    qwen: torch.Tensor,
    text: TextLayout,
    sheet: Sequence[torch.Tensor],
    condition: torch.Tensor,
    clean: torch.Tensor,
    k: int,
    noisy: torch.Tensor,
    cleanliness: float,
    *,
    active: Sequence[Sequence[int]],
    geometry: Geometry,
) -> dict:
    total = geometry.latents
    if tuple(clean.shape) != (24, total, *TARGET_LATENT_HW):
        raise ValueError(f"clean carrier {tuple(clean.shape)} != {(24, total, *TARGET_LATENT_HW)}")
    if tuple(condition.shape) != (24, total, *CONDITION_LATENT_HW):
        raise ValueError(f"condition {tuple(condition.shape)} != {(24, total, *CONDITION_LATENT_HW)}")
    if int(qwen.shape[0]) != text.total:
        raise ValueError(f"qwen rows {int(qwen.shape[0])} != text.total {text.total}")

    doc, needed_p = build_chunk(
        text,
        k=k,
        geometry=geometry,
        active=active,
        n_vae_sheet=len(sheet),
        cleanliness=float(cleanliness),
    )

    p_offsets = []
    cur = text.t0 + text.t1
    for p_len in text.p:
        p_offsets.append((cur, cur + int(p_len)))
        cur += int(p_len)
    qwen_parts = [qwen[: text.t0 + text.t1]] + [qwen[p_offsets[j][0] : p_offsets[j][1]] for j in needed_p]
    qwen_k = torch.cat(qwen_parts, dim=0)
    text_stop = doc.text_rows
    if int(qwen_k.shape[0]) != text_stop:
        raise RuntimeError(f"sliced qwen rows {int(qwen_k.shape[0])} != document text_rows {text_stop}")

    first_lat, last_lat = geometry.spans()[k]
    groups = doc.groups

    def size_of(name):
        return groups[name][1] - groups[name][0] if name in groups else 0

    pieces = [patchify_video(latent.unsqueeze(0)) for latent in sheet]
    if k > 0:
        pieces.append(patchify_video(clean[:, 0:1].float().unsqueeze(0)))
    comp = doc.slots[:-1]
    comp_rows = sum(size_of(f"zh_{i}") for i in range(len(comp)))
    rec_rows = size_of("zh_recent")
    if comp_rows:
        pieces.append(torch.zeros(1, comp_rows, PATCH_DIM))
    if rec_rows:
        slot = doc.slots[-1]
        pieces.append(patchify_video(clean[:, list(slot.latents)].float().unsqueeze(0)))
    pieces.append(patchify_video(condition[:, first_lat:last_lat].float().unsqueeze(0)))
    pieces.append(patchify_video(noisy.float().unsqueeze(0)))
    video = torch.cat(pieces, dim=1)
    length = doc.length
    if video.shape[1] != length - text_stop:
        raise RuntimeError(f"patched video rows {video.shape[1]} != {length - text_stop}")

    compression_groups: dict[str, list[torch.Tensor]] = {}
    compression_rows: dict[str, list[torch.Tensor]] = {}
    if comp_rows:
        cursor = groups["zh_0"][0] - text_stop
        for idx, (name, tensor) in enumerate(compress_side(clean.float(), comp)):
            blk = groups[f"zh_{idx}"]
            if int(tensor.shape[0]) != blk[1] - blk[0]:
                raise RuntimeError(f"{name} tokens {int(tensor.shape[0])} != block {blk[1] - blk[0]}")
            compression_groups.setdefault(name, []).append(tensor)
            compression_rows.setdefault(name, []).append(
                torch.arange(cursor, cursor + tensor.shape[0], dtype=torch.long)
            )
            cursor += int(tensor.shape[0])

    tags = torch.full((length,), VIDEO_TAG, dtype=torch.long)
    tags[:text_stop] = TEXT_TAG
    times, inverse = np.unique(doc.row_time.astype(np.float32), return_inverse=True)
    return {
        "hidden_states": video,
        "audio_hidden_states": qwen.new_zeros(1, 0, 32),
        "encoder_hidden_states": qwen_k.unsqueeze(0),
        "timestep": torch.from_numpy(np.ascontiguousarray(times)),
        "timestep_indices": torch.from_numpy(np.ascontiguousarray(inverse.astype(np.int64))),
        "token_tags": tags,
        "position_ids": torch.from_numpy(np.ascontiguousarray(doc.positions.astype(np.float32))),
        "video_indices": torch.arange(text_stop, length, dtype=torch.long),
        "audio_indices": torch.zeros(0, dtype=torch.long),
        "text_indices": torch.arange(0, text_stop, dtype=torch.long),
        "attention_mask": doc.plan,
        "refiner_mask": doc.refiner_plan,
        "compression_groups": {name: torch.cat(parts, dim=0) for name, parts in compression_groups.items()},
        "compression_rows": {name: torch.cat(parts, dim=0) for name, parts in compression_rows.items()},
        "length": length,
        "groups": groups,
        "chunks": (k,),
        "document": doc,
    }
