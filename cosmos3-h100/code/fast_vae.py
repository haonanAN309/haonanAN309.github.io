"""Isolated decoder-only experiments for the pinned AutoencoderKLWan.

vae_pad   : native symmetric spatial padding, preserve one-sided temporal context.
vae_norm  : compile just FP32 vector normalization, learned gain and SiLU.
vae_chunk : prime on the first latent, then decode multiple causal steps per call.

Install once on an eval-mode pipeline. Call the returned reset() before each
request and verify(stats, cfg) after the request. No changes to VAE encode,
decoder weights, scheduler, spatial resolution or the guardrail path.
"""
from functools import wraps

import torch
import torch.nn.functional as F
from diffusers.models.autoencoders import autoencoder_kl_wan as wan


OPTIONS = {"vae_pad", "vae_norm", "vae_chunk"}


def _convolution(layer, stats):
    w, wr, h, hb, past, future = layer._padding
    if w != wr or h != hb or future or layer.padding != (0, 0, 0) or layer.padding_mode != "zeros":
        raise ValueError("Expected Wan zero-padded causal convolution")

    @wraps(layer.forward)
    def forward(x, cache_x=None):
        pad_t = past
        if cache_x is not None and past:
            x = torch.cat((cache_x.to(x.device), x), dim=2)
            pad_t -= cache_x.shape[2]
        if pad_t:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        out = F.conv3d(x, layer.weight, layer.bias, layer.stride, (0, h, w), layer.dilation, layer.groups)
        if h or w:
            stats["vae_pad_hits"] += 1
        return out

    layer.forward = forward
    return int(bool(h or w))


def _norm_silu(rows, gamma, scale):
    # Avoid issuing eager operations on the largest (T,H,W) feature maps when
    # torch.compile is disabled or the recompile limit has been reached.
    if not torch.compiler.is_compiling():
        raise RuntimeError("Wan normalization graph fell back to eager")
    unit = F.normalize(rows.float(), dim=-1).to(rows.dtype)
    return F.silu(unit * scale * gamma)


def _install_norms(decoder, stats):
    compiled = torch.compile(_norm_silu, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True})

    def patch(norm):
        if not isinstance(norm, wan.WanRMS_norm) or not norm.channel_first or norm.gamma.ndim != 4 or norm.bias != 0:
            raise ValueError("Expected channel-first, bias-free, 5D Wan RMS normalization")

        @wraps(norm.forward)
        def fused(x):
            # One row per voxel. Reuse the channels-last layout if already present.
            n, c, t, h, w = x.shape
            rows = x.movedim(1, -1).contiguous().view(-1, c)
            result = compiled(rows, norm.gamma.view(-1), norm.scale)
            stats["vae_norm_hits"] += 1
            return result.view(n, t, h, w, c).movedim(-1, 1)

        norm.forward = fused

    blocks = [m for m in decoder.modules() if isinstance(m, wan.WanResidualBlock)]
    if not blocks or not all(isinstance(m.nonlinearity, torch.nn.SiLU) for m in [*blocks, decoder]):
        raise ValueError("Expected SiLU in the residual blocks and decoder output")
    for block in blocks:
        patch(block.norm1)
        patch(block.norm2)
        block.nonlinearity = torch.nn.Identity()
    patch(decoder.norm_out)
    decoder.nonlinearity = torch.nn.Identity()
    return 2 * len(blocks) + 1


def _chunk_decode(vae, z, size, return_dict):
    # The first latent emits exactly one frame and primes both temporal
    # upsamplers. Later chunks use the same rolling two-frame caches as stock.
    vae.clear_cache()
    try:
        x = vae.post_quant_conv(z)
        decoded = []
        for start in (0, *range(1, x.shape[2], size)):
            vae._conv_idx = [0]
            stop = 1 if start == 0 else start + size
            chunk = vae.decoder(x[:, :, start:stop], feat_cache=vae._feat_map, feat_idx=vae._conv_idx,
                                first_chunk=(start == 0))
            decoded.append(chunk)
        out = torch.cat(decoded, dim=2)
        if vae.config.patch_size is not None:
            out = wan.unpatchify(out, patch_size=vae.config.patch_size)
        out = out.clamp(-1.0, 1.0)
    finally:
        vae.clear_cache()
    return wan.DecoderOutput(sample=out) if return_dict else (out,)


def _size(cfg):
    size = cfg.get("vae_chunk_size", 2) if "vae_chunk" in cfg.get("options", ()) else 1
    if type(size) is not int or size < 1:
        raise ValueError("vae_chunk_size must be a positive integer")
    return size


def install(pipe, stats, cfg):
    options = OPTIONS.intersection(cfg.get("options", ()))
    if not options:
        return lambda: None
    vae = pipe.vae
    if not isinstance(vae, wan.AutoencoderKLWan) or vae.training or vae.use_tiling or not vae.config.is_residual:
        raise ValueError("Expected un-tiled Wan 2.2 residual VAE in eval mode")
    if getattr(vae, "_fast_vae_active", False):
        raise ValueError("fast_vae already installed")
    size = _size(cfg)
    norm_count = pad_count = 0
    if "vae_pad" in options:
        pad_count = sum(_convolution(m, stats) for m in vae.decoder.modules() if isinstance(m, wan.WanCausalConv3d))
    if "vae_norm" in options:
        from torch._dynamo.utils import counters
        norm_count = _install_norms(vae.decoder, stats)

    def reset():
        stats.update(vae_fast_hits=0, vae_latents=0, vae_chunks=0, vae_chunk_size=size,
                     vae_pad_hits=0, vae_pad_sites=pad_count, vae_norm_hits=0,
                     vae_norm_sites=norm_count, vae_norm_new_graphs=0)

    def count_chunk(module, inputs):
        stats["vae_chunks"] += 1

    original = vae._decode

    @wraps(original)
    def decode(z, return_dict=True):
        if torch.is_grad_enabled() or vae.training or vae.use_tiling or z.ndim != 5 or z.shape[0] != 1:
            raise RuntimeError("Expected single-sample, un-tiled Wan inference")
        if norm_count:
            graphs = counters["stats"]["unique_graphs"]
        if "vae_chunk" in options:
            output = _chunk_decode(vae, z, size, return_dict)
        else:
            output = original(z, return_dict=return_dict)
        if norm_count:
            stats["vae_norm_new_graphs"] += counters["stats"]["unique_graphs"] - graphs
        stats["vae_latents"] += z.shape[2]
        stats["vae_fast_hits"] += 1
        return output

    reset()
    vae.decoder.register_forward_pre_hook(count_chunk)
    vae._decode = decode
    vae._fast_vae_active = True
    return reset


def verify(stats, cfg):
    options = OPTIONS.intersection(cfg.get("options", ()))
    if not options:
        return
    size = _size(cfg)
    n = stats["vae_latents"]
    chunks = 1 + (n - 1 + size - 1) // size
    if stats["vae_fast_hits"] != 1 or n < 1 or stats["vae_chunks"] != chunks or stats["vae_chunk_size"] != size:
        raise RuntimeError(f"Wan decoder chunk count mismatch: {stats}")
    for name in ("vae_norm", "vae_pad"):
        if name in options:
            sites = stats[f"{name}_sites"]
            if not sites or stats[f"{name}_hits"] != sites * chunks:
                raise RuntimeError(f"Wan decoder path missing {name}: {stats}")

