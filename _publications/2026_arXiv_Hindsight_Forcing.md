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

## Abstract

Few-step autoregressive video diffusion enables real-time streaming generation, with each generated chunk serving as historical context for subsequent generation. To avoid the memory explosion of backpropagation through time, previous self-rollout methods typically truncate cross-chunk gradients or detach historical latents. As a result, earlier denoising computations receive no downstream feedback through the generated history on how to synthesize frames that facilitate subsequent generation, leading to visual drift and structural collapse as rollouts extend. To address this limitation, we propose Hindsight Forcing, which allows historical chunks to learn directly from future outcomes by decoupling forward generation from backward credit assignment via a latent straight-through bridge. In the forward pass, each chunk completes a full multi-step rollout to update the KV cache. In the backward pass, the bridge routes gradients from future losses back to a single selected denoising step per historical chunk, training both the context writer and historical denoiser on shared parameters without retaining the full trajectory graph. Remarkably, Hindsight Forcing requires no additional model parameters, architecture modifications, or separate trajectory replay. Extensive experiments on VBench demonstrate that Hindsight Forcing outperforms existing baselines in overall visual quality and dynamic motion, while ablation studies validate the benefit of supervising historical denoising.
