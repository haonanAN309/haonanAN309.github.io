"""Prepare a pure text-to-video input without encoding an empty video."""
import torch
from diffusers.utils.torch_utils import randn_tensor


def _geometry(pipe, kw):
    """Restrict both fast paths to a full grid of noisy Nano video patches."""
    if kw.get("enable_sound") or any(kw.get(k) is not None for k in (
        "image", "video", "action", "sound_latents", "action_latents"
    )):
        return None
    f, h, w = (kw.get(k) for k in ("num_frames", "height", "width"))
    if not all(isinstance(i, int) and i > 0 for i in (f, h, w)) or f == 1:
        return None
    vae = pipe.vae.config
    cfg = pipe.transformer.config
    dt, ds, z = vae.scale_factor_temporal, vae.scale_factor_spatial, vae.z_dim
    if (dt, ds, z, cfg.latent_channel, cfg.latent_patch_size) != (4, 16, 48, 48, 2):
        return None
    if (f - 1) % dt or h % ds or w % ds:
        return None
    shape = (1, z, (f - 1) // dt + 1, h // ds, w // ds)
    x = kw.get("latents")
    if x is not None and (not isinstance(x, torch.Tensor) or tuple(x.shape) != shape):
        return None
    return shape


def _unconditioned(shape, kw):
    """Same 12 outputs as prepare_latents, including the empty action frame list."""
    device, dtype = kw.get("device", "cuda"), kw.get("dtype", torch.bfloat16)
    mask = torch.zeros((shape[2], 1, 1), device=device, dtype=dtype)
    x = kw.get("latents")
    if x is None:
        x = randn_tensor(shape, generator=kw.get("generator"), device=device, dtype=dtype)
    else:
        x = x.to(device=device, dtype=dtype)
    return x, None, None, kw.get("fps", 24.0), None, mask, None, None, None, None, None, []
