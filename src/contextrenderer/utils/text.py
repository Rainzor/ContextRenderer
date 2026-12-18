"""Bind Qwen vision tokens and compile their three-axis rotary positions."""

from __future__ import annotations

import itertools
import re

import numpy as np
import torch
from PIL import Image

from ..inference.context import QWEN_ANCHOR_TOKENS, QWEN_SHEET_TOKENS
from ..inference.layout import TextLayout


def _load_image(path, size):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))


_VISION = re.compile(r"<\|image_pad\|>×(\d+)|<\|video_pad\|>×(\d+)|<\|vision_start\|>|<\|vision_end\|>")


def bind_token_ids(tokenizer, text: str) -> list[int]:
    ids: list[int] = []
    cursor = 0
    image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    video_pad = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    vision_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    for match in _VISION.finditer(text):
        prose = text[cursor : match.start()]
        if prose:
            ids.extend(tokenizer(prose, add_special_tokens=False)["input_ids"])
        if match.group(1):
            ids.extend([image_pad] * int(match.group(1)))
        elif match.group(2):
            ids.extend([video_pad] * int(match.group(2)))
        elif match.group(0) == "<|vision_start|>":
            ids.append(vision_start)
        elif match.group(0) == "<|vision_end|>":
            ids.append(vision_end)
        else:
            raise ValueError(f"unhandled vision marker {match.group(0)}")
        cursor = match.end()
    tail = text[cursor:]
    if tail:
        ids.extend(tokenizer(tail, add_special_tokens=False)["input_ids"])
    return ids


def rewrite_pad_counts(text: str, image_counts: list[int], video_counts: list[int]) -> str:
    images = iter(image_counts)
    videos = iter(video_counts)

    def replace(match: re.Match) -> str:
        if match.group(1):
            return f"<|image_pad|>×{next(images)}"
        if match.group(2):
            return f"<|video_pad|>×{next(videos)}"
        return match.group(0)

    rewritten = _VISION.sub(replace, text)
    try:
        next(images)
    except StopIteration:
        pass
    else:
        raise ValueError("image pad markers and image counts disagree")
    try:
        next(videos)
    except StopIteration:
        pass
    else:
        raise ValueError("video pad markers and video counts disagree")
    return rewritten


def vision_position_ids(start: int, grid, spatial_merge: int) -> torch.Tensor:
    temporal = torch.arange(int(grid[0]))
    height = torch.arange(int(grid[1]) // spatial_merge) + start
    width = torch.arange(int(grid[2]) // spatial_merge) + start
    time_grid, height_grid, width_grid = torch.meshgrid(temporal, height, width, indexing="ij")
    vision = torch.stack((time_grid, height_grid, width_grid), dim=0).reshape(3, -1)
    vision[0] += start
    return vision


def compiled_rope_index(
    input_ids: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    spatial_merge: int,
) -> torch.Tensor:
    if input_ids.ndim != 2 or mm_token_type_ids.shape != input_ids.shape:
        raise ValueError("input ids and modality ids must share shape [batch, sequence]")
    position_ids = torch.zeros(3, input_ids.shape[0], input_ids.shape[1], dtype=torch.long)
    grids = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }
    for batch_idx in range(input_ids.shape[0]):
        pieces = []
        current = 0
        grouped = itertools.groupby(enumerate(mm_token_type_ids[batch_idx].tolist()), lambda item: item[1])
        for modality, group in grouped:
            rows = list(group)
            start, end = rows[0][0], rows[-1][0] + 1
            if modality == 0:
                length = end - start
                pieces.append(torch.arange(length).view(1, -1).expand(3, -1) + current)
                current += length
                continue
            grid = next(grids[modality])
            vision = vision_position_ids(current, grid, spatial_merge)
            if vision.shape[1] != end - start:
                raise ValueError(
                    f"modality {modality} spans {end - start} tokens but the grid covers {vision.shape[1]}"
                )
            pieces.append(vision)
            extent = (
                (int(grid[1]), int(grid[2]))
                if modality == 1
                else (int(grid[0]), int(grid[1]), int(grid[2]))
            )
            current += max(extent) // spatial_merge
        positions = torch.cat(pieces, dim=1)
        if positions.shape[1] != input_ids.shape[1]:
            raise ValueError(
                f"rope positions cover {positions.shape[1]} tokens, sequence has {input_ids.shape[1]}"
            )
        position_ids[:, batch_idx] = positions
    return position_ids


def _t1_pieces(t1_text: str, sheet_count: int) -> tuple[str, ...]:
    if sheet_count == 0:
        if t1_text:
            raise ValueError("T1 has text but no sheet")
        return ()
    lines = t1_text.split("\n")
    if len(lines) != 2 * sheet_count:
        raise ValueError(f"T1 has {len(lines)} lines for {sheet_count} sheets")
    pieces = []
    for index in range(sheet_count):
        picture, sentence = lines[2 * index], lines[2 * index + 1]
        number = index + 2
        if not picture.startswith(f"<Picture {number}>: ") or not sentence.startswith(
            f"<Picture {number}> is "
        ):
            raise ValueError(f"T1 sheet {index} is not <Picture {number}>")
        pieces.append(picture + "\n" + sentence + ("\n" if index + 1 < sheet_count else ""))
    if "".join(pieces) != t1_text:
        raise ValueError("T1 pieces do not rebuild the T1 text")
    return tuple(pieces)


def split_t1_pieces(t1_text: str) -> tuple[str, ...]:
    if not t1_text:
        return ()
    lines = t1_text.split("\n")
    if len(lines) % 2:
        raise ValueError(f"T1 has {len(lines)} lines, not two per sheet")
    return _t1_pieces(t1_text, len(lines) // 2)


def t1_sheet_rows(tokenizer, t1_text: str, t1_ids: list[int], image_tokens: list[int]) -> list[list[int]]:
    pieces = split_t1_pieces(t1_text)
    if len(pieces) != len(image_tokens):
        raise RuntimeError(f"T1 has {len(pieces)} sheets and {len(image_tokens)} images")
    spans, cursor, ids = [], 0, []
    for piece, tokens in zip(pieces, image_tokens, strict=True):
        bound = bind_token_ids(tokenizer, rewrite_pad_counts(piece, [tokens], []))
        spans.append([cursor, cursor + len(bound)])
        cursor += len(bound)
        ids.extend(bound)
    if ids != list(t1_ids):
        raise RuntimeError("the T1 sheet pieces do not bind to the T1 ids")
    return spans


VIDEO_GRID = [[2, 32, 56]]


def _vision_counts(segment):
    images = [e for e in segment.elements if e.kind == "image"]
    videos = [e for e in segment.elements if e.kind == "video"]
    image_tokens = [QWEN_ANCHOR_TOKENS if segment.name == "T0" else QWEN_SHEET_TOKENS for _ in images]
    return image_tokens, [int(v.tokens) for v in videos]


def bind_segments(tokenizer, document, image_tokens=None, video_tokens=None):
    ids, lengths, sheet_rows = [], [], []
    image_cursor = video_cursor = 0
    for segment in document.segments:
        fixed_images, fixed_videos = _vision_counts(segment)
        images = (
            fixed_images
            if image_tokens is None
            else image_tokens[image_cursor : image_cursor + len(fixed_images)]
        )
        videos = (
            fixed_videos
            if video_tokens is None
            else video_tokens[video_cursor : video_cursor + len(fixed_videos)]
        )
        image_cursor += len(fixed_images)
        video_cursor += len(fixed_videos)
        text = rewrite_pad_counts(segment.text, images, videos)
        bound = bind_token_ids(tokenizer, text)
        if segment.name == "T1":
            sheet_rows = t1_sheet_rows(tokenizer, text, bound, images) if segment.text else []
        ids.extend(bound)
        lengths.append(len(bound))
    return ids, lengths, sheet_rows


def encode_chunk(adapter, document, cond_4frames_896x512: np.ndarray) -> tuple[torch.Tensor, dict]:
    images = [
        Image.fromarray(_load_image(e.path, e.size))
        for s in document.segments
        for e in s.elements
        if e.kind == "image" and e.path
    ]
    p = adapter.processor
    iv = p.image_processor(images=images, return_tensors="pt")
    vv = p.video_processor(
        videos=[
            torch.from_numpy(np.ascontiguousarray(cond_4frames_896x512)).permute(0, 3, 1, 2).contiguous()
        ],
        do_sample_frames=False,
        **({"cap_pixels_per_frame": False} if hasattr(p.video_processor, "cap_pixels_per_frame") else {}),
        input_data_format="channels_first",
        return_tensors="pt",
    )
    ig, vg = iv["image_grid_thw"], vv["video_grid_thw"]
    merge = int(p.image_processor.merge_size) ** 2
    expected_ig = [[1, 48, 84]] + [[1, 48, 72]] * (len(images) - 1)
    if vg.tolist() != VIDEO_GRID or ig.tolist() != expected_ig:
        raise ValueError(
            f"Qwen vision grid mismatch: vg={vg.tolist()}, ig={ig.tolist()}, expected_ig={expected_ig}"
        )
    image_tokens = [int(g.prod()) // merge for g in ig]
    video_tokens = [int(g.prod()) // merge for g in vg]
    ids, lengths, sheet_rows = bind_segments(p.tokenizer, document, image_tokens, video_tokens)
    host = torch.tensor(ids, dtype=torch.long)[None]
    mm = torch.zeros_like(host, dtype=torch.int32)
    mm[host == adapter.image_token_id] = 1
    mm[host == adapter.video_token_id] = 2
    positions = compiled_rope_index(
        host, mm, ig, vg, int(adapter.model.config.vision_config.spatial_merge_size)
    )
    dev = next(adapter.parameters()).device
    with torch.inference_mode():
        hidden = (
            adapter.model(
                input_ids=host.to(dev),
                attention_mask=torch.ones_like(host, device=dev),
                position_ids=positions.to(dev),
                pixel_values=iv["pixel_values"].to(dev, dtype=torch.bfloat16),
                image_grid_thw=ig.to(dev),
                pixel_values_videos=vv["pixel_values_videos"].to(dev, dtype=torch.bfloat16),
                video_grid_thw=vg.to(dev),
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[0]
            .to(torch.bfloat16)
            .cpu()
        )
    if hidden.shape[0] != len(ids) or hidden.shape[1] != 5120:
        raise ValueError(f"unexpected Qwen hidden shape {tuple(hidden.shape)} for {len(ids)} tokens")
    meta = {
        "segment_rows": [int(x) for x in lengths],
        "t1_sheet_rows": [[int(a), int(b)] for a, b in sheet_rows],
        "prefix": tuple(s.text for s in document.segments[:2]),
    }
    return hidden, meta


def join_context(encoded_chunks: list[tuple[torch.Tensor, dict] | None]) -> tuple[torch.Tensor, TextLayout]:
    if not encoded_chunks:
        raise ValueError("no encoded Qwen chunks to join")
    first_item = next((item for item in encoded_chunks if item is not None), None)
    if first_item is None:
        raise ValueError("all encoded Qwen chunks are None")
    first_hidden, first_meta = first_item
    t0, t1, _ = (int(x) for x in first_meta["segment_rows"])
    t1_sheets = tuple((int(a), int(b)) for a, b in first_meta["t1_sheet_rows"])
    parts = [first_hidden[: t0 + t1]]
    p_lengths = []
    for k, item in enumerate(encoded_chunks):
        if item is None:
            p_lengths.append(0)
            continue
        h_k, m_k = item
        r0, r1, rp = (int(x) for x in m_k["segment_rows"])
        if (r0, r1) != (t0, t1):
            raise RuntimeError(f"chunk {k} T0/T1 rows {(r0, r1)} != chunk 0 {(t0, t1)}")
        if m_k["prefix"] != first_meta["prefix"]:
            raise RuntimeError(f"Chunk {k} has a different prefix")
        p_slice = h_k[r0 + r1 :]
        if int(p_slice.shape[0]) != rp:
            raise RuntimeError(f"chunk {k} P slice {int(p_slice.shape[0])} != {rp}")
        parts.append(p_slice)
        p_lengths.append(rp)
    return torch.cat(parts, dim=0), TextLayout(t0=t0, t1=t1, p=tuple(p_lengths), t1_sheets=t1_sheets)


def load_encoder(base, device):
    """Only the first 50 language layers and their unnormalized output are used."""
    import inspect

    from transformers import Qwen3VLConfig, Qwen3VLModel, Qwen3VLProcessor

    from .native import read_shards

    root = base / "text_encoder"
    cfg = Qwen3VLConfig.from_pretrained(root, local_files_only=True)
    cfg.text_config.num_hidden_layers = 50
    cfg.text_config.use_cache = False
    for part in (cfg, cfg.text_config, cfg.vision_config):
        part._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3VLModel(cfg)
    model.language_model.norm = torch.nn.Identity()
    keys = set(model.state_dict())
    data = {
        k.removeprefix("model."): v
        for k, v in read_shards(root, lambda k: k.removeprefix("model.") in keys)
    }
    model.load_state_dict(data, assign=True, strict=True)
    model.to(dtype=torch.bfloat16)
    # Recreate the two non-persistent rotary buffers in FP32 after meta initialization.
    lm, visual = model.language_model, model.visual
    lm.rotary_emb = type(lm.rotary_emb)(cfg.text_config)
    vision_rope = type(visual.rotary_pos_emb)
    vision = cfg.vision_config
    if "dim" in inspect.signature(vision_rope).parameters:
        visual.rotary_pos_emb = vision_rope(vision.hidden_size // vision.num_heads // 2)
    else:
        visual.rotary_pos_emb = vision_rope(vision)
    adapter = torch.nn.Module()
    adapter.model = model
    adapter.processor = Qwen3VLProcessor.from_pretrained(base / "processor", local_files_only=True)
    adapter.image_token_id = cfg.image_token_id
    adapter.video_token_id = cfg.video_token_id
    return adapter.requires_grad_(False).eval().to(device)
