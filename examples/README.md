# Example inputs

Choose a proxy to guide the motion and a first frame to set the look. Each folder has everything you need for one shot after [setup](../README.md#quick-start). We rendered all seven videos with the BF16 adapter and seed 0. See [Reproducibility](../docs/inference.md#reproducibility) for guidance on comparing runs.

| Example | Proxy video | First frame | Text and references | Frames | Result |
| --- | --- | --- | --- | ---: | --- |
| [Paper forest](paper-river/) | [Depth](paper-river/proxy.mp4) | [River](paper-river/first.png) | [Prompt](paper-river/prompt.txt) | 124 | [Watch](../assets/gallery/results/paper-river.mp4) |
| [Ink wash](ink-wall/) | [RGB gameplay](ink-wall/proxy.mp4) | [Courtyard](ink-wall/first.png) | [Prompt](ink-wall/prompt.txt) | 124 | [Watch](../assets/gallery/results/ink-wall.mp4) |
| [Frontier](frontier/) | [Graybox](frontier/proxy.mp4) | [Fence](frontier/first.png) | [Prompt](frontier/prompt.txt) | 124 | [Watch](../assets/gallery/results/frontier.mp4) |
| [Apache flight](flight/) | [Voxels](flight/proxy.mp4) | [Valley](flight/first.png) | [Prompt](flight/prompt.txt) | 124 | [Watch](../assets/gallery/results/flight.mp4) |
| [Wafer alley](wafer-alley/) | [Color blockout](wafer-alley/proxy.mp4) | [Alley](wafer-alley/first.png) | [Timeline](wafer-alley/timeline.json) · [Runner](wafer-alley/subject.png) | 124 | [Watch](../assets/gallery/results/wafer-alley.mp4) |
| [Palm Street](palm-street/) | [Semantic map](palm-street/proxy.mp4) | [Street](palm-street/first.png) | [Timeline](palm-street/timeline.json) · [Walker](palm-street/hero.png) · [Pedestrian](palm-street/entrant.png) | 226 | [Watch](../assets/gallery/results/palm-street.mp4) |
| [Ukiyo-e](ukiyo-e/) | [Geometry (DUV)](ukiyo-e/proxy.mp4) | [Night street](ukiyo-e/first.png) | [Timeline](ukiyo-e/timeline.json) · [Palanquin](ukiyo-e/palanquin.png) · [Passenger](ukiyo-e/passenger.png) | 124 | [Watch](../assets/gallery/results/ukiyo-e.mp4) |

From the repository root, check inputs on CPU without weights or render a clip with the BF16 adapter. Use any folder above with `--example`.

```bash
python scripts/render.py --example examples/flight --check-inputs
python scripts/render.py --example examples/flight --seed 0 --out flight.mp4
python scripts/render.py --example examples/ukiyo-e --seed 0 --out ukiyo-e.mp4
```

The pipeline reads `options.json` when present. Keep it with the clip to preserve cropping and resizing. For a walkthrough of timed references, see [Palm Street](../docs/dynamic-context.md).
