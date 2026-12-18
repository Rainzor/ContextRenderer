<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/contextrenderer-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/contextrenderer-lockup-light.svg">
  <img alt="ContextRenderer" src="assets/contextrenderer-lockup-light.svg" width="425">
</picture>

<h2 align="center">Dynamic-Context Video Generation for Interactive Game Worlds</h2>

[Runze&nbsp;Wang](https://rainzor.github.io/)<sup>1\*</sup>, [Fei&nbsp;Zha](https://char-1232323.github.io/zhafei.io/)<sup>1\*</sup>, [Bing&nbsp;He](https://github.com/hebing-sjtu)<sup>2\*</sup>, Ke&nbsp;Xu<sup>1</sup>, Zhongyuan&nbsp;Wu<sup>3</sup>,<br>
[Yuxuan&nbsp;Xie](https://yuxuanxie.github.io/)<sup>4</sup>, Wenzheng&nbsp;Wu<sup>1</sup>, [Zhongyuan&nbsp;Liu](https://digiartomnis.github.io/index.html)<sup>1†</sup>, [Youcheng&nbsp;Cai](https://youchengcai.github.io/)<sup>1†</sup>, [Ligang&nbsp;Liu](http://staff.ustc.edu.cn/~lgliu/)<sup>1</sup><br>
<sup>1</sup>USTC &nbsp;·&nbsp; <sup>2</sup>SJTU &nbsp;·&nbsp; <sup>3</sup>UBC &nbsp;·&nbsp; <sup>4</sup>HIT<br>
<sup>\*</sup>Equal contribution &nbsp;·&nbsp; <sup>†</sup>Corresponding authors

<p align="center">
  <a href="https://rainzor.github.io/contextrenderer/"><img src="assets/links/project.png" alt="Project Page" width="130"></a>
  <a href="https://arxiv.org/abs/2611.25838"><img src="assets/links/paper.png" alt="arXiv 2611.25838" width="138"></a>
  <a href="https://rainzor.github.io/contextrenderer/#film"><img src="assets/links/video.png" alt="Video overview" width="130"></a>
  <a href="https://huggingface.co/Rainzor/ContextRenderer"><img src="assets/links/weights.png" alt="Hugging Face weights" width="138"></a>
  <img src="assets/links/dataset.png" alt="Dataset release planned" width="146">
</p>

<p align="center"><strong>ContextRenderer</strong> lets you restyle a game world and direct the action as the shot unfolds.</p>

</div>

## 📢 News

- **2026-12-18** · We released the [inference code](src/contextrenderer/) and [BF16 adapter weights](https://huggingface.co/Rainzor/ContextRenderer) for **ContextRenderer-H3-FAR-4step**.
- **2026-11-19** · We posted the [ContextRenderer paper](https://arxiv.org/abs/2611.25838) on arXiv.

## ✨ Highlights

1. **Any Proxy, Any World.** Use depth, semantic masks, graybox animation, or gameplay to guide the action and camera path. A first frame and prompt set the look.

2. **Dynamic Context for Interactive Generation.** Schedule prompts and character references on a timeline to change the action or introduce a new character mid-shot.

3. **Four-Step Autoregressive Rendering.** The MiniMax-H3 adapter renders each chunk in four denoising steps and carries a compressed visual history into the next chunk.

<a name="anyproxy2anyworld"></a>

## 🌍 AnyProxy2AnyWorld

A traveler crosses the same river in a paper forest and a candy valley. Both renders follow one depth clip.

[![A river crossing shown as a depth map, original game footage, a paper forest and a candy valley](assets/gallery/river.webp)](assets/gallery/river.mp4)

[![The same wall vault in a semantic view, the original color clip, Ink wash and Paper stage](assets/gallery/wall.webp)](assets/gallery/wall.mp4)

[![Four proxy and render pairs showing a frontier vault, an Apache flight, a wafer alley and a passenger leaving a palanquin on an ukiyo-e night street.](assets/gallery/worlds.webp)](assets/gallery/worlds.mp4)

*Candy valley and Paper stage are earlier renders included for comparison.*

<a name="dynamic-context"></a>

## 🎬 Dynamic Context

In **Palm Street**, the [timeline](docs/dynamic-context.md) activates a second character reference at frame 68. A pedestrian in green enters from the right and crosses in front of the walker in red.

[![A second character reference appears at frame 68. A man in green walks in front of the person in red.](assets/gallery/context.webp)](assets/gallery/context.mp4)

<a name="quick-start"></a>

## 🚀 Quick Start

[ContextRenderer-H3-FAR-4step](https://huggingface.co/Rainzor/ContextRenderer/tree/main/H3-FAR-4step) renders silent 1344 × 768 video at 24 fps.

```bash
git clone https://github.com/Rainzor/ContextRenderer.git
cd ContextRenderer

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

<a name="download-the-weights"></a>

Download [MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3) and the [BF16 adapter](https://huggingface.co/Rainzor/ContextRenderer) separately. Request access if prompted.

```bash
hf auth login
python scripts/prepare_h3.py --dir ./MiniMax-H3

hf download Rainzor/ContextRenderer \
  --include "H3-FAR-4step/*" \
  --local-dir ./weights
```

<a name="run-inference"></a>

Try **Paper forest** with a depth clip or **Palm Street** with two timed character references.

```bash
python scripts/render.py --example examples/paper-river --out river.mp4
python scripts/render.py --example examples/palm-street --out palm.mp4
```

Browse all [seven examples](examples/) with their inputs and outputs, or follow the [inference guide](docs/inference.md) to render your own clips.

<a name="citation"></a>

## 📖 Citation

The paper’s metrics and the [overview film](assets/overview.mp4) reflect earlier experiments.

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

<a name="acknowledgments"></a>

## 🙏 Acknowledgments

Our inference code builds on [SolarRenderer](https://github.com/Enderfga/SolarRenderer), [SolarWM](https://github.com/Junchao-cs/SolarWM), and [Diffusers](https://github.com/huggingface/diffusers).

<a name="license"></a>

## 📄 License

[Code](LICENSE) · [Model terms](LICENSE-MODEL) · [Credits and media terms](NOTICE)
