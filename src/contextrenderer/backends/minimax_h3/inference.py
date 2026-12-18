"""Single-device rendering in three passes. No model servers or external encoders."""

import gc
import hashlib

import torch
from PIL import Image

from ...utils.video import resize_input
from .adapter import DEFAULT_CONFIG
from .base import verify_base
from .codec import (
    _mean_call,
    decode_dit_latent,
    load_vae,
    load_video_latent_stats,
    normalize_cached_latent,
)
from .context import ANCHOR_SIZE, SHEET_SIZE
from .encoder import encode_chunk, join_context, load_encoder
from .layout import (
    TARGET_LATENT_HW,
    forward_inputs,
    pack_chunk,
    resolve_effective_cap_p,
    unpatchify_video,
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
    from .transformer import load_renderer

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
