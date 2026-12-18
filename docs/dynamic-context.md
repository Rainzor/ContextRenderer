# Dynamic Context

[Quick Start](../README.md#quick-start) · [Inference guide](inference.md) · [Timeline JSON](../examples/palm-street/timeline.json)

In [Palm Street](../examples/palm-street/), the [walker](../examples/palm-street/hero.png) stays active for all seven chunks. The [pedestrian](../examples/palm-street/entrant.png) has `"active_chunks": [2, 3, 4, 5, 6]` in the [timeline](../examples/palm-street/timeline.json). His reference becomes active at frame 68, shortly before he steps into view from the right. Frame and chunk indices start at zero.

| Chunk | Frames | Active references | Action |
| ---: | --- | --- | --- |
| 0 | 0–33 | Walker | Walk toward the ocean |
| 1 | 34–67 | Walker | Keep to the white line |
| 2 | 68–101 | Both | The pedestrian enters from the right |
| 3 | 102–135 | Both | He crosses the far lane |
| 4 | 136–169 | Both | He steps over the yellow lines |
| 5 | 170–203 | Both | He passes in front of the walker |
| 6 | 204–225 | Both | He leaves on the left as the walker continues |

## Render Palm Street

After [setup](inference.md#setup), run the bundled example from the repository root.

```bash
python scripts/render.py --example examples/palm-street --out palm-street.mp4
```

### Equivalent command with explicit paths

To reproduce the [result](../assets/gallery/results/palm-street.mp4) with explicit paths, use the [semantic proxy](../examples/palm-street/proxy.mp4) and [first frame](../examples/palm-street/first.png) from the same folder.

```bash
python scripts/render.py --proxy examples/palm-street/proxy.mp4 \
  --first examples/palm-street/first.png --timeline examples/palm-street/timeline.json \
  --semantic --center-crop --seed 0 --out palm-street.mp4
```

## Write your own timeline

Use one non-empty string per chunk in `chunks`. Optional top-level strings `style`, `environment` and `lighting` describe the whole shot. List up to four `subjects` in order of first appearance. Each needs a landscape 3:2 image `path` relative to the JSON file and a `description`. Optional `active_chunks` lists zero-based indices. Omitting it activates the reference throughout.

In this pipeline, each short segment is called a chunk. The renderer works in groups of 34 frames followed by a final 22-frame group. A 124-frame clip uses 34 + 34 + 34 + 22. A 158-frame clip adds one 34-frame group. Other lengths repeat the final proxy frame up to the next supported boundary, with a minimum of 124. Output is trimmed to the input length. Provide prompts for the aligned length shown by `--check-inputs`.
