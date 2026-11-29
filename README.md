<h1 align="center">ContextRenderer: Dynamic-Context Video Generation for Interactive Game Worlds</h1>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/contextrenderer-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/contextrenderer-lockup-light.svg">
  <img alt="ContextRenderer" src="assets/contextrenderer-lockup-light.svg" width="420">
</picture>

[![Project Page](https://img.shields.io/badge/Project-Page-d98a0b.svg)](https://rainzor.github.io/contextrenderer/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.25838-b31b1b.svg)](https://arxiv.org/abs/2611.25838)
[![PDF](https://img.shields.io/badge/Paper-PDF-2563eb.svg)](https://arxiv.org/pdf/2611.25838)

[Runze Wang](https://rainzor.github.io/)<sup>1\*</sup>, [Fei Zha](https://char-1232323.github.io/zhafei.io/)<sup>1\*</sup>, [Bing He](https://github.com/hebing-sjtu)<sup>2\*</sup>, Ke Xu<sup>1</sup>, Zhongyuan Wu<sup>3</sup>,<br>
[Yuxuan Xie](https://yuxuanxie.github.io/)<sup>4</sup>, Wenzheng Wu<sup>1</sup>, [Zhongyuan Liu](https://digiartomnis.github.io/index.html)<sup>1†</sup>, [Youcheng Cai](https://youchengcai.github.io/)<sup>1†</sup>, [Ligang Liu](http://staff.ustc.edu.cn/~lgliu/)<sup>1</sup>

<sup>1</sup>USTC &nbsp;·&nbsp; <sup>2</sup>SJTU &nbsp;·&nbsp; <sup>3</sup>UBC &nbsp;·&nbsp; <sup>4</sup>HIT<br>
<sup>\*</sup>Equal contribution &nbsp;·&nbsp; <sup>†</sup>Corresponding authors

</div>

## News

- **November 2026** · The [paper](https://arxiv.org/abs/2611.25838) and [interactive project page](https://rainzor.github.io/contextrenderer/) are online.

## Interactive demos

One graybox sequence drives both the Western and Xianxia scenes below. In the [two-world demo](https://rainzor.github.io/contextrenderer/#two), drag the divider during playback to compare how the same movements appear in each world.

| Graybox input | Western output | Xianxia output |
| :---: | :---: | :---: |
| [![Graybox car beside a wall](assets/previs.jpg)](https://rainzor.github.io/contextrenderer/#two) | [![Wooden carriage beside a sunlit wall](assets/western.jpg)](https://rainzor.github.io/contextrenderer/#two) | [![Jade carriage beside a courtyard wall](assets/xianxia.jpg)](https://rainzor.github.io/contextrenderer/#two) |

- **[Long-horizon interaction](https://rainzor.github.io/contextrenderer/#sustained)** — In Harbor, select *Walk away* and then *Return to car* to see the parked sedan leave and re-enter view. Switch to Western to follow the transition from melee combat to driving.
- **[Proxy and world variations](https://rainzor.github.io/contextrenderer/#mx)** — Pick an action, a proxy, and a world to explore the input representations and rendered appearances.
- **[Overview film](https://rainzor.github.io/contextrenderer/#film)** — Watch the 79-second tour of the results.

## Method

Interactive game world models separate executable world evolution from visual generation, using video models to render engine-provided scene representations into detailed observations. During sustained gameplay, however, existing generative renderers struggle to follow changing conditions while preserving visual continuity across diverse proxies and target styles.

We introduce **ContextRenderer**, an autoregressive video diffusion framework that combines refreshed world conditions with compressed visual history:

- **Dynamic-Context Learning (DCL)**: Trains chunk-wise responses to live updates in text prompts, subject references, and engine proxies.
- **Recurrent History Compression (RHC)**: Maintains multi-rate compressed visual history within a bounded token budget for minute-long interactive rollouts and long-range subject recall.
- **Cross-Representation Flow Alignment (CRFA)**: Bridges diverse proxy formats (graybox, voxel, low-poly, semantic, depth, etc.) and target worlds through a shared high-fidelity reconstruction.
- **WorldPrism**: An interaction-centric dataset drawn from agent-built worlds, AAA gameplay, and open-source videos, pairing multiple renderings of shared content with chunk-level annotations.

<p align="center">
  <img src="assets/method-architecture.webp" alt="ContextRenderer Architecture" width="100%">
</p>

## Citation

If you find ContextRenderer useful in your research, please consider citing:

```bibtex
@article{wang2026contextrenderer,
  title={ContextRenderer: Dynamic-Context Video Generation for Interactive Game Worlds},
  author={Wang, Runze and Zha, Fei and He, Bing and Xu, Ke and Wu, Zhongyuan and Xie, Yuxuan and Wu, Wenzheng and Liu, Zhongyuan and Cai, Youcheng and Liu, Ligang},
  journal={arXiv preprint arXiv:2611.25838},
  year={2026}
}
```
