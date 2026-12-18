"""Single-device rendering in three passes. No model servers or external encoders."""

import gc
import hashlib
import json
import os
import tempfile
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from ..models.adapter import DEFAULT_CONFIG
from ..utils.base import verify_base
from .context import (
    ANCHOR_SIZE,
    CONDITION_SIZE,
    SHEET_SIZE,
    compile_context,
    plan_frames,
    sheet_rule_size,
)
from .layout import (
    TARGET_LATENT_HW,
    forward_inputs,
    pack_chunk,
    resolve_effective_cap_p,
    unpatchify_video,
)
from ..utils.text import encode_chunk, join_context, load_encoder
from ..utils.video import (
    _mean_call,
    decode_dit_latent,
    load_vae,
    load_video_latent_stats,
    normalize_cached_latent,
)


def resize_input(image, size, method, center_crop):
    if center_crop:
        w, h = image.size
        aspect = size[0] / size[1]
        if w / h > aspect:
            keep = round(h * aspect)
            left = (w - keep) // 2
            image = image.crop((left, 0, left + keep, h))
        else:
            keep = round(w / aspect)
            top = (h - keep) // 2
            image = image.crop((0, top, w, top + keep))
    return image.resize(size, method)


def read_proxy(path, nearest=False, *, center_crop=False, config=DEFAULT_CONFIG):
    method = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    with av.open(str(path)) as stream:
        rate = stream.streams.video[0].average_rate
        if not rate or abs(float(rate) - 24) > 0.001:
            raise ValueError(f"Expected a 24 fps proxy, got {rate}. Resample the clip explicitly.")
        frames = [
            np.asarray(
                resize_input(
                    Image.fromarray(frame.to_ndarray(format="rgb24")), CONDITION_SIZE, method, center_crop
                )
            )
            for frame in stream.decode(video=0)
        ]
    if not frames:
        raise ValueError("Empty proxy")
    plan = plan_frames(len(frames), config=config)
    return plan, np.stack([frames[i] for i in plan.source_indices])


def write_video(path, frames):
    path = Path(path)
    if path.suffix.lower() != ".mp4":
        raise ValueError("Output must end in .mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "video.mp4"
        with av.open(str(target), "w") as output:
            stream = output.add_stream("libx264", rate=24)
            stream.width, stream.height = frames.shape[2], frames.shape[1]
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "17", "preset": "medium"}
            output.metadata["comment"] = "AI-generated video by ContextRenderer with MiniMax H3"
            for frame in frames:
                output.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            output.mux(stream.encode())
        # Publish only the finished video. A concurrent writer keeps its file.
        os.link(target, path)


def read_context(plan, first, prompt=None, timeline=None, *, prompt_text=None, proxy_note=""):
    with Image.open(first) as image:
        image.verify()
    if sum(x is not None for x in (prompt, prompt_text, timeline)) != 1:
        raise ValueError("Provide one prompt or one timeline")
    args = {}
    if timeline is None:
        if prompt is not None:
            prompt_text = Path(prompt).read_text(encoding="utf-8")
        args["prompt"] = prompt_text.strip()
        if not args["prompt"]:
            raise ValueError("Empty prompt")
    else:
        timeline = Path(timeline)
        spec = json.loads(timeline.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or set(spec) - {
            "chunks",
            "subjects",
            "style",
            "environment",
            "lighting",
        }:
            raise ValueError("Unexpected timeline fields")
        chunks = spec.get("chunks")
        if (
            not isinstance(chunks, list)
            or len(chunks) != plan.chunks
            or not all(isinstance(x, str) and x.strip() for x in chunks)
        ):
            raise ValueError(f"Expected {plan.chunks} non-empty chunk prompts")
        for key in ("style", "environment", "lighting"):
            if key in spec and (not isinstance(spec[key], str) or not spec[key].strip()):
                raise ValueError(f"Expected a non-empty string for {key}")
        refs = spec.get("subjects", [])
        if not isinstance(refs, list) or len(refs) > 4:
            raise ValueError("Use up to four subject sheets")
        last = -1
        for ref in refs:
            if (
                not isinstance(ref, dict)
                or set(ref) - {"path", "description", "active_chunks"}
                or not all(isinstance(ref.get(k), str) and ref[k].strip() for k in ("description", "path"))
            ):
                raise ValueError("Each subject needs a path, description and optional active_chunks")
            path = (timeline.parent / ref["path"]).resolve()
            with Image.open(path) as image:
                if sheet_rule_size(*image.size) != SHEET_SIZE:
                    raise ValueError("Use landscape 3:2 subject sheets")
                image.verify()
            active = ref.get("active_chunks", list(range(plan.chunks)))
            if (
                not isinstance(active, list)
                or not active
                or not all(type(x) is int and 0 <= x < plan.chunks for x in active)
            ):
                raise ValueError("Invalid subject chunk index")
            if min(active) < last:
                raise ValueError("List subjects in order of first appearance")
            last = min(active)
            ref["path"] = str(path)
        args = {k: spec[k] for k in ("style", "environment", "lighting") if k in spec}
        args.update(chunk_prompts=chunks, subjects=refs)
    return compile_context(
        plan, anchor_image_path=str(Path(first).resolve()), proxy_note=proxy_note, **args
    )


def initial_noise(seed, chunk, shape):
    # Draw the entire aligned clip before slicing, so chunk boundaries preserve the noise stream.
    address = f"derived_blake2b_v1|{int(seed)}|initial|{chunk}|0"
    digest = hashlib.blake2b(address.encode(), digest_size=8).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest, "big") % (1 << 63))
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def sample_chunk(velocity, noise, *, locked=None, config=DEFAULT_CONFIG):
    """Follow the four-step schedule and preserve the first latent if supplied."""
    current = noise.clone().float()
    if locked is not None:
        current[:, 0] = locked
    for step in range(config.sampling_steps_per_chunk):
        sigma, next_sigma = config.sigmas[step : step + 2]
        update = velocity(current, 1.0 - sigma).float()
        current = current + (sigma - next_sigma) * update
        if locked is not None:
            current[:, 0] = locked
    return current


def rollout(predict, plan, context, first, proxy, refs, qwen, text, seed):
    """Advance one chunk at a time. Only previously rendered latents enter history."""
    geo = plan.geometry(cap_p=resolve_effective_cap_p(text))
    generated = torch.zeros(24, geo.latents, *TARGET_LATENT_HW)
    generated[:, 0] = first
    for k, (start, end) in enumerate(geo.spans()):
        print(f"Rendering chunk {k + 1}/{geo.chunks}", flush=True)

        def velocity(current, t, k=k, start=start, end=end):
            packed = pack_chunk(
                qwen, text, refs, proxy, generated, k, current, t, active=context.active, geometry=geo
            )
            args = forward_inputs(packed)
            result = predict(args)
            a, b = packed["groups"][f"zn_{k}"]
            offset = packed["document"].text_rows
            return (
                unpatchify_video(
                    result[:, a - offset : b - offset], end - start, *TARGET_LATENT_HW, channels=24
                )[0]
                .float()
                .cpu()
            )

        initial = initial_noise(seed, k, generated.shape)[:, start:end]
        sample = sample_chunk(
            velocity, initial, locked=first if k == 0 else None, config=plan.config
        )
        if not torch.isfinite(sample).all():
            raise RuntimeError(f"Non-finite output at chunk {k}")
        generated[:, start:end] = sample
    return generated


def on_device(inputs, device):
    def move(value):
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        return value.to(device) if torch.is_tensor(value) else value

    out = move(inputs)
    for key in ("hidden_states", "encoder_hidden_states", "audio_hidden_states"):
        out[key] = out[key].bfloat16()
    return out


def release_memory():
    gc.collect()
    torch.cuda.empty_cache()


def image_latent(vae, path, size, stats, center_crop):
    with Image.open(path) as image:
        rgb = resize_input(image.convert("RGB"), size, Image.Resampling.LANCZOS, center_crop)
    return normalize_cached_latent(_mean_call(vae, "encode_images", rgb), *stats)


@torch.inference_mode()
def render(base, adapter, plan, frames, context, first, seed=0, device="cuda:0", *, center_crop=False):
    from ..models.transformer import load_renderer

    verify_base(base)
    if not torch.cuda.is_available():
        raise RuntimeError("Rendering requires a CUDA device")
    device = torch.device(device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The selected GPU needs native BF16 support")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False

    print("Encoding the proxy, first frame and subject sheets", flush=True)
    stats = load_video_latent_stats(base)
    vae = load_vae(base, device)
    proxy = normalize_cached_latent(_mean_call(vae, "encode_videos", frames), *stats)
    anchor = image_latent(vae, first, ANCHOR_SIZE, stats, center_crop)[:, 0]
    refs = [image_latent(vae, p, SHEET_SIZE, stats, center_crop) for p in context.subject_paths]
    vae.cpu()
    release_memory()

    print("Encoding the multimodal context", flush=True)
    encoder = load_encoder(base, device)
    qwen, text = join_context(
        [
            encode_chunk(encoder, doc, frames[list(indices)])
            for doc, indices in zip(context.documents, plan.chunk_sample_frames, strict=True)
        ]
    )
    del encoder
    release_memory()

    print("Loading the renderer", flush=True)
    model = load_renderer(base, adapter, device)
    latents = rollout(
        lambda args, renderer=model: renderer(**on_device(args, device)),
        plan,
        context,
        anchor,
        proxy,
        refs,
        qwen,
        text,
        seed,
    )
    del model
    release_memory()
    return decode_dit_latent(
        vae.to(device), latents, *stats, frames=plan.aligned_frames, width=1344, height=768
    )[: plan.total_frames]
