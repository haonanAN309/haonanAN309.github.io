"""Opt-in Cosmos3 io paths for serial, single-request inference with all guardrails.

Install before timing wrappers. Call reset() before each request, leave output_type='pil'
and safety checks enabled, and export the returned res.video[:120] with export_frames().
The uint8 option changes res.video from PIL frames to checked RGB uint8 [T,H,W,3].
One process owns one recipe. No changes to library classes, global dtype or cuDNN flags.
"""
from functools import wraps
import logging

import imageio
import numpy as np
import torch


OPTIONS = {"guard_gpu", "uint8", "vae_cl3d"}


class _GuardErrors(logging.Handler):
    """The pinned Qwen3Guard logs internal errors and returns True. Reject such samples."""
    failed = False

    def emit(self, record):
        if not record.getMessage().startswith("GUARDRAIL BLOCKED:"):
            self.failed = True


def _instrument_guards(pipe, stats, resident):
    from cosmos_guardrail import CosmosSafetyChecker
    from cosmos_guardrail.cosmos_guardrail import logger

    checker = pipe.safety_checker
    if not isinstance(checker, CosmosSafetyChecker):
        raise ValueError("fast_io requires an enabled CosmosSafetyChecker")
    target = pipe._get_execution_device()
    pending = False
    if resident:
        original_to = checker.to
        original_to(target)
        # The checker owns two GuardrailRunners. Their models are exposed through
        # nn_models, not checker.parameters(). Verify actual placement once.
        devices = {p.device for module in checker.nn_models for p in module.parameters()}
        if len(devices) != 1 or not all(d.type == target.type and target.index in (None, d.index) for d in devices):
            raise RuntimeError(f"Guardrail placement mismatch: {devices}, expected {target}")

        @wraps(original_to)
        def move(device=None, dtype=None):
            nonlocal pending
            # Only elide the immediate finally: .to("cpu") following a guard call.
            # Explicit moves outside these calls (including teardown) are honored.
            if pending and device == "cpu" and dtype is None:
                pending = False
                stats["guard_offload_skips"] += 1
                stats["guard_gpu_hits"] += int(target.type == "cuda")
                return None
            pending = False
            return original_to(device=device, dtype=dtype)

        checker.to = move

    def monitor(fn, kind):
        @wraps(fn)
        def call(value):
            nonlocal pending
            errors = _GuardErrors(level=logging.ERROR)
            logger.addHandler(errors)
            try:
                result = fn(value)
            finally:
                logger.removeHandler(errors)
                pending = resident
            if errors.failed:
                raise RuntimeError(f"Cosmos {kind} guardrail logged an internal error")
            stats[f"guard_{kind}_hits"] += 1
            if kind == "video":
                stats["guard_video_frames"] += len(value)
            return result
        return call

    checker.check_text_safety = monitor(checker.check_text_safety, "text")
    checker.check_video_safety = monitor(checker.check_video_safety, "video")


def _uint8_video(pipe, stats):
    processor = pipe.video_processor
    previous = processor.postprocess_video
    original_check = pipe._apply_video_safety_check

    @wraps(previous)
    def postprocess(video, output_type="np", **kwargs):
        if (output_type != "pil" or kwargs or not processor.config.do_normalize
                or video.ndim != 5 or tuple(video.shape[:2]) != (1, 3)):
            return previous(video, output_type=output_type, **kwargs)
        # VaeImageProcessor uses (x * .5 + .5).clamp(0,1), converts to float32
        # and then rounds to nearest even. The official np branch truncates.
        frames = processor._denormalize_conditionally(video[0].permute(1, 0, 2, 3))
        pixels = frames.float().mul_(255).round_().to(dtype=torch.uint8, memory_format=torch.channels_last)
        rgb = pixels.permute(0, 2, 3, 1).cpu().numpy()
        stats["uint8_hits"] += 1
        return [rgb]

    @wraps(original_check)
    def check(video, output_type, device):
        if output_type != "pil" or not isinstance(video, np.ndarray):
            return original_check(video, output_type=output_type, device=device)
        if video.dtype != np.uint8 or video.ndim != 4 or video.shape[-1] != 3:
            raise ValueError("Expected THWC uint8 RGB guardrail input")
        # Match the pinned helper's move, call, cleanup and rejection path. Always
        # keep the returned frames: face pixelation may replace the input array.
        checker = pipe.safety_checker
        checker.to(device)
        try:
            checked = checker.check_video_safety(video)
        finally:
            checker.to("cpu")
        if checked is None:
            raise ValueError("Cosmos Guardrail detected unsafe content in the generated video.")
        if not isinstance(checked, np.ndarray) or checked.dtype != np.uint8 or checked.shape != video.shape:
            raise ValueError("Unexpected video guardrail output")
        return np.ascontiguousarray(checked)

    processor.postprocess_video = postprocess
    pipe._apply_video_safety_check = check


def _channels_last(vae, stats):
    # Wan mixes Conv2d, Conv3d and RMSNorm weights. Applying the 5D memory
    # format to the entire VAE would fail for tensors with other ranks.
    fmt = torch.channels_last_3d
    decoder = (vae.post_quant_conv, vae.decoder)
    for block in decoder:
        torch.nn.utils.convert_conv3d_weight_memory_format(block, fmt)
    convs = [m for block in decoder for m in block.modules() if isinstance(m, torch.nn.Conv3d)]
    if not convs or not all(m.weight.is_contiguous(memory_format=fmt) for m in convs):
        raise RuntimeError("Wan decoder Conv3d weights did not adopt channels_last_3d")

    def prepare(module, args):
        x, *rest = args
        z = x.contiguous(memory_format=fmt)
        if z.is_contiguous(memory_format=fmt) and module.weight.is_contiguous(memory_format=fmt):
            stats["vae_cl3d_hits"] += 1
            stats["vae_cl3d_weights"] = len(convs)
        return (z, *rest)

    vae.post_quant_conv.register_forward_pre_hook(prepare)


def setup(pipe, stats, cfg):
    """Install options guard_gpu, uint8, vae_cl3d on this pipeline and return reset()."""
    options = set(cfg.get("options", ())) & OPTIONS

    def reset():
        stats.update(guard_text_hits=0, guard_video_hits=0, guard_video_frames=0,
                     guard_gpu_hits=0, guard_offload_skips=0, uint8_hits=0, uint8_export_hits=0,
                     vae_cl3d_hits=0, vae_cl3d_weights=0)

    if not options:
        return lambda: None
    if getattr(pipe, "_fast_io_active", False):
        raise ValueError("fast_io is already installed")
    if not (cfg.get("extra") or {}).get("enable_safety_check", True):
        raise ValueError("fast_io requires full text and video checks")
    reset()
    _instrument_guards(pipe, stats, "guard_gpu" in options)
    if "uint8" in options:
        _uint8_video(pipe, stats)
    if "vae_cl3d" in options:
        _channels_last(pipe.vae, stats)
    pipe._fast_io_active = True
    return reset


def export_frames(video_frames, output_video_path, fps=24, quality=9, bitrate=None, macro_block_size=1, *, stats=None):
    """Use the pinned export_to_video writer settings, never rescale uint8 by another 255."""
    output_video_path = str(output_video_path)
    if not isinstance(video_frames, np.ndarray):
        from diffusers.utils import export_to_video

        return export_to_video(video_frames, output_video_path, fps=fps, quality=quality,
                               bitrate=bitrate, macro_block_size=macro_block_size)
    if (video_frames.dtype != np.uint8 or video_frames.ndim != 4
            or video_frames.shape[-1] != 3 or not len(video_frames)):
        raise ValueError("Expected non-empty THWC uint8 frames")
    if stats is not None and (stats.get("guard_text_hits") != 1 or stats.get("guard_video_hits") != 1
                              or stats.get("guard_video_frames", 0) < len(video_frames)):
        raise RuntimeError("No complete text and video safety checks for this request")
    with imageio.get_writer(output_video_path, fps=fps, quality=quality, bitrate=bitrate,
                            macro_block_size=macro_block_size) as writer:
        for frame in video_frames:
            writer.append_data(frame)
    if stats is not None:
        stats["uint8_export_hits"] += 1
    return output_video_path

