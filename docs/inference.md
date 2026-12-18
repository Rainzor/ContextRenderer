# Inference with ContextRenderer-H3-FAR-4step

[Project overview](../README.md) · [Setup](#setup) · [Examples](#examples) · [Timeline](dynamic-context.md) · [Python](#python-inputs-and-outputs)

You can check the examples on CPU without weights. Rendering requires one CUDA GPU with native BF16 support.

## Setup

Follow [Quick Start](../README.md#quick-start) to create a virtual environment and install the package. Run all commands from the repository root with the environment active. In a new shell, run `source .venv/bin/activate` again.

If you need a specific CUDA build, install matching [PyTorch and torchvision packages](https://pytorch.org/get-started/locally/) in the environment before running `python -m pip install -e .`. The renderer uses PyTorch SDPA. No separate FlashAttention installation is required.

### Check the inputs

You can validate any [example](../examples/) on CPU before downloading weights. Try a depth clip and a semantic map first.

```bash
python scripts/render.py --example examples/paper-river --check-inputs
python scripts/render.py --example examples/palm-street --check-inputs
```

Expect 124 frames and 4 chunks for Paper forest, and 226 frames, 7 chunks and 2 character references for Palm Street.

### Model files

Review the [model terms](../LICENSE-MODEL) and follow the [download instructions](../README.md#download-the-weights). The preparation script downloads the pinned Ref2VA components. The BF16 adapter combines both LoRAs, history projections and the weights and bias of the H3 output layer in one file.

```text
MiniMax-H3/
└── Ref2VA/
weights/
└── H3-FAR-4step/
    ├── config.json
    ├── contextrenderer_h3_4step.safetensors
    ├── LICENSE
    └── NOTICE
```

If you already have the files, skip the downloads. Pass the parent of `Ref2VA/` to `--h3` and the directory containing both adapter files to `--weights`. To verify them before rendering, run

```bash
python scripts/render.py --check-models
```

## Examples

[Browse seven examples](../examples/) with their proxy videos, first frames, prompts and reference renders. Use `--example` to load the files and any clip options from a folder. The [Quick Start](../README.md#run-inference) examples use the default seed of 0.

```bash
python scripts/render.py --example examples/paper-river --seed 0 --out river.mp4
python scripts/render.py --example examples/flight --seed 0 --out flight.mp4
python scripts/render.py --example examples/palm-street --seed 0 --out palm-street.mp4
```

These commands use `./MiniMax-H3` and `./weights/H3-FAR-4step` by default. Choose a new output path if you already rendered a clip.

To compare two ways to guide a wall vault, try [RGB gameplay](../examples/ink-wall/) and [graybox geometry](../examples/frontier/). For timed references, try [Wafer alley](../examples/wafer-alley/) with one runner or [Palm Street](dynamic-context.md) with two pedestrians.

## Supply your own files

```bash
python scripts/render.py --h3 ./MiniMax-H3 --weights ./weights/H3-FAR-4step \
  --proxy gameplay.mp4 --first first.png --prompt prompt.txt --out scene.mp4
```

- **Proxy.** Supply a constant 24 fps video. `--structure` is an alias for `--proxy`. Use `--semantic` for nearest-neighbor resizing of discrete labels. The conditioning video is resized to 896 × 512.
- **First frame.** Align the composition with the first proxy frame. A coherent starting view helps the model follow the camera. The first latent stays fixed during sampling.
- **Text.** Write a UTF-8 prompt file, or pass [`--timeline timeline.json`](dynamic-context.md) instead. The same prompt applies across the shot unless you supply a timeline.
- **Aspect ratio.** The default resizes to fit the model canvas. `--center-crop` crops the proxy and VAE image inputs to the target aspect ratio before resizing. The multimodal encoder sees the full reference images.
- **Output.** The renderer writes a new, silent 1344 × 768 MP4 at 24 fps. Existing files are protected. Use `--check-inputs` to validate the input and see its frame and chunk counts without loading weights.

To make a portable example, place `proxy.mp4`, `first.png` and exactly one of `prompt.txt` or `timeline.json` together. Optional `options.json` accepts only the boolean keys `semantic` and `center_crop`. Clip options come from the folder when you use `--example`. Model paths, seed, device and output stay under your control.

## Python inputs and outputs

Use [ContextRendererPipeline](../src/contextrenderer/pipeline.py) to render a bundled example directly from Python.

```python
from contextrenderer import ContextRendererPipeline

pipe = ContextRendererPipeline()
pipe(example="examples/palm-street", seed=0, out="crossing.mp4")
```

To pass individual files and get RGB frames in memory, omit `out`.

```python
from pathlib import Path
from contextrenderer import ContextRendererPipeline

pipe = ContextRendererPipeline(h3="MiniMax-H3", weights="weights/H3-FAR-4step", device="cuda:0")
clip = dict(
    proxy="examples/paper-river/proxy.mp4",
    first="examples/paper-river/first.png",
    prompt=Path("examples/paper-river/prompt.txt"),
)
info = pipe.check_inputs(**clip)
video = pipe(**clip, seed=0)
assert video.shape == (info.frames, 768, 1344, 3)
```

A Python `str` prompt is literal text. Use `pathlib.Path` for a prompt file. A `timeline` is always a JSON file path. Pass `out="clip.mp4"` to receive the output path instead of the RGB uint8 array. The VAE, multimodal encoder and renderer load in stages on each invocation.

## Reproducibility

We rendered the [seven examples](../examples/) with the pinned [MiniMax H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/Ref2VA) base model, the [BF16 adapter](#model-files) and seed 0. All four denoising steps share the H3 output layer.

Keep `config.json` next to the adapter. The loader verifies the adapter’s SHA-256 and checks the chunk size, history window and sampling schedule against the [bundled settings](../src/contextrenderer/backends/minimax_h3/config.json).

Record the Git commit and adapter SHA-256 with your results. Even with the same seed, individual frames can vary between runs. Occlusions, fast camera turns and long shots can cause drift.

## Code layout

- [Pipeline](../src/contextrenderer/pipeline.py) and [CLI](../src/contextrenderer/cli.py) handle render requests, model checks and output paths.
- [Clip inputs](../src/contextrenderer/context/) resolve examples and validate prompts, timelines and character references. [Video utilities](../src/contextrenderer/utils/video.py) handle resizing and MP4 files.
- The [MiniMax H3 backend](../src/contextrenderer/backends/minimax_h3/backend.py) builds the frame plan and multimodal context. It verifies the adapter before calling the [renderer](../src/contextrenderer/backends/minimax_h3/inference.py).

## Acknowledgments

Our inference code builds on [SolarRenderer](https://github.com/Enderfga/SolarRenderer), [SolarWM](https://github.com/Junchao-cs/SolarWM), [FramePack](https://github.com/lllyasviel/FramePack), and [Diffusers](https://github.com/huggingface/diffusers). Our four-step sampler builds on the [interval velocity formulation](https://arxiv.org/abs/2612.05524).

See [LICENSE](../LICENSE) for the inference code, [NOTICE](../NOTICE) for attribution and media scope, and [LICENSE-MODEL](../LICENSE-MODEL) for the model terms. Label AI-generated results when sharing them.
