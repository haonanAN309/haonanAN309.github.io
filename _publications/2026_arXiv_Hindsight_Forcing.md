---
title: "[arXiv 2027] Hindsight Forcing: Learning Better History from the Future in Autoregressive Video Diffusion"
collection: publications
category: first_author
pinned: true
permalink: /publication/2026_arXiv_Hindsight_Forcing
excerpt: '**Haonan An**, Yihang Tao, Yu Guo, Renlong Chen, Jiasheng Zhang, Yuguang Fang'
date: 2026-11-20
paperurl: 'https://arxiv.org/pdf/2611.27074'
projecturl: 'https://haonanan309.github.io/Hindsight-Forcing/'
codeurl: 'https://github.com/haonanAN309/Hindsight-Forcing'
---

{{ page.excerpt }}

Autoregressive video models generate a video one segment at a time. Each segment guides the next, so a small mistake early on can grow as the video continues. To save memory, many training methods cut off the feedback that would help the model learn from those later mistakes.

Hindsight Forcing sends that feedback to one denoising step in each earlier segment. The model can then learn to generate frames that make the video easier to continue, without keeping every denoising step in memory or adding new parameters.
