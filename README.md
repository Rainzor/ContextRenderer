<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/contextrenderer-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/contextrenderer-lockup-light.svg">
  <img alt="ContextRenderer" src="assets/contextrenderer-lockup-light.svg" width="365">
</picture>

**Dynamic-Context Video Generation for Interactive Game Worlds**

[Runze&nbsp;Wang](https://rainzor.github.io/)<sup>1\*</sup>, [Fei&nbsp;Zha](https://char-1232323.github.io/zhafei.io/)<sup>1\*</sup>, [Bing&nbsp;He](https://github.com/hebing-sjtu)<sup>2\*</sup>, Ke&nbsp;Xu<sup>1</sup>, Zhongyuan&nbsp;Wu<sup>3</sup>,<br>
[Yuxuan&nbsp;Xie](https://yuxuanxie.github.io/)<sup>4</sup>, Wenzheng&nbsp;Wu<sup>1</sup>, [Zhongyuan&nbsp;Liu](https://digiartomnis.github.io/index.html)<sup>1†</sup>, [Youcheng&nbsp;Cai](https://youchengcai.github.io/)<sup>1†</sup>, [Ligang&nbsp;Liu](http://staff.ustc.edu.cn/~lgliu/)<sup>1</sup><br>
<sup>1</sup>USTC &nbsp;·&nbsp; <sup>2</sup>SJTU &nbsp;·&nbsp; <sup>3</sup>UBC &nbsp;·&nbsp; <sup>4</sup>HIT<br>
<sup>\*</sup>Equal contribution &nbsp;·&nbsp; <sup>†</sup>Corresponding authors

[Project Page](https://rainzor.github.io/contextrenderer/) &nbsp;·&nbsp; [Paper](https://arxiv.org/abs/2611.25838) &nbsp;·&nbsp; [Weights](https://huggingface.co/Rainzor/ContextRenderer)

</div>

**ContextRenderer** turns a game-engine clip into a new video. The clip guides the action and camera path, while a first frame and a prompt set the look. A timeline lets you change the action or introduce a character partway through the shot.

**[ContextRenderer-H3-FAR-4step](https://huggingface.co/Rainzor/ContextRenderer/tree/main/H3-FAR-4step)** runs on **MiniMax-H3** with a BF16 adapter. It renders each chunk in **four steps** and outputs 1344 × 768 video at 24 fps.

## AnyProxy2AnyWorld

The proxy can be a depth video, a sequence of semantic masks, a graybox animation, or gameplay footage. In the first comparison, a traveler wades through a paper forest and a candy valley. Both shots follow the same depth video, with a different first frame and prompt for each world.

[![A river crossing shown as a depth map, original game footage, a paper forest and a candy valley](assets/gallery/river.webp)](assets/gallery/river.mp4)

[![The same wall vault in a semantic view, the original color clip, a brush painting and a paper diorama](assets/gallery/wall.webp)](assets/gallery/wall.mp4)

[![Four proxy and render pairs showing a frontier vault, an Apache flight, a wafer alley and a passenger leaving a palanquin on an ukiyo-e night street.](assets/gallery/worlds.webp)](assets/gallery/worlds.mp4)

## Dynamic Context

The [timeline](docs/dynamic-context.md) specifies a prompt and active character references for each chunk. In **Palm Street**, the walker’s reference stays active throughout the shot. A second reference takes effect just before a pedestrian enters from the right and crosses in front of him.

[![A second character reference appears at frame 68. A man in green walks in front of the person in red.](assets/gallery/context.webp)](assets/gallery/context.mp4)

## Quick Start

```bash
git clone https://github.com/Rainzor/ContextRenderer.git
cd ContextRenderer

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

<a name="download-the-weights"></a>

Download the Ref2VA components of [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and the ContextRenderer adapter separately. The adapter goes in `weights/H3-FAR-4step/`.

```bash
hf auth login
python scripts/prepare_h3.py --dir ./MiniMax-H3

hf download Rainzor/ContextRenderer \
  --include "H3-FAR-4step/*" \
  --local-dir ./weights
```

<a name="run-inference"></a>

**Paper forest** renders the river crossing from a depth video and a single prompt. **Palm Street** pairs a semantic map with two timed character references.

```bash
python scripts/render.py --example examples/paper-river --out river.mp4
python scripts/render.py --example examples/palm-street --out palm.mp4
```

Browse all [seven examples](examples/) with their inputs and outputs, or follow the [inference guide](docs/inference.md) to render your own clips.

## Citation

```bibtex
@article{wang2026contextrenderer,
  title={ContextRenderer:
    Dynamic-Context Video Generation
    for Interactive Game Worlds},
  author={Wang, Runze and Zha, Fei and
    He, Bing and Xu, Ke and
    Wu, Zhongyuan and Xie, Yuxuan and
    Wu, Wenzheng and Liu, Zhongyuan and
    Cai, Youcheng and Liu, Ligang},
  journal={arXiv preprint
    arXiv:2611.25838},
  year={2026}
}
```

## Acknowledgments

Our inference code builds on [SolarRenderer](https://github.com/Enderfga/SolarRenderer), [SolarWM](https://github.com/Junchao-cs/SolarWM), and [Diffusers](https://github.com/huggingface/diffusers).

## License

[Code](LICENSE) · [Model terms](LICENSE-MODEL) · [Credits and media terms](NOTICE)
