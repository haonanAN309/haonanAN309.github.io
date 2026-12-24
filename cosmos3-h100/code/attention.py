"""Single-H100 attention for the two optimized Cosmos3-Nano recipes.

Use one pipeline per process. Install FA3 before the decoder hooks and install
SageAttention (24 steps only) after them, before the first compiled call.
Both installers return a function to reset counters before each video.
"""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path

import torch
from diffusers.models import attention_dispatch as dispatch
from diffusers.models.transformers import transformer_cosmos3 as cosmos


FA3 = dispatch.AttentionBackendName._FLASH_3_HUB
FA3_REVISION = "acb0f42e6901d3e9effa8a83bd32bc2bf0cfdfc2"
SAGE_REVISION = "eed55afe8c3213a2e32a7d6aec150fd79d6e49f5"


def _check_source(path, expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise RuntimeError("Attention source differs from the measured version. Check the pinned dependencies.")


def _check_model(model):
    device = next(model.parameters()).device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("Expected an H100 with SM90 support")
    if len(model.layers) != 36 or model.training or model.is_cache_enabled:
        raise RuntimeError("Expected a fresh Cosmos3-Nano transformer in evaluation mode")
    for layer in model.layers:
        a = layer.self_attn
        if (type(a.processor) is not cosmos.Cosmos3AttnProcessor or a.processor._parallel_config is not None
                or (a.num_attention_heads, a.num_key_value_heads, a.head_dim) != (32, 8, 128)):
            raise RuntimeError("Expected single-device Cosmos3-Nano attention with 32:8 GQA")
    return device


@torch.inference_mode()
def _probe_fa3(device):
    # Run before warm-up with a private generator. Check both text and video GQA.
    rng = torch.Generator(device="cpu").manual_seed(32768)
    for nq, nk, causal in ((67, 67, True), (131, 198, False)):
        q, k, v = [torch.randn((1, n, h, 128), generator=rng).bfloat16()
                   for n, h in ((nq, 32), (nk, 8), (nk, 8))]
        out = dispatch.dispatch_attention_fn(
            q.to(device), k.to(device), v.to(device), is_causal=causal, enable_gqa=True, backend=FA3,
        ).cpu()
        if out.dtype != q.dtype or out.shape != q.shape:
            raise RuntimeError("Unexpected FA3 output shape or dtype")
        q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
        scores = (q @ k.repeat_interleave(4, 1).transpose(-1, -2)) / (128 ** 0.5)
        if causal:
            scores.masked_fill_(torch.ones(nq, nk, dtype=torch.bool).triu(1), -torch.inf)
        ref = (scores.softmax(-1) @ v.repeat_interleave(4, 1)).transpose(1, 2)
        torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.015)


def install_fa3(pipe, stats):
    model = pipe.transformer
    device = _check_model(model)
    # Resolve the recorded commit directly instead of following the mutable v1 tag.
    config = dispatch._HUB_KERNELS_REGISTRY[FA3]
    if config.repo_id != "kernels-community/flash-attn3" or config.kernel_fn is not None:
        raise RuntimeError("Use the pinned Diffusers revision in a fresh process")
    config.revision, config.version = FA3_REVISION, None
    model.set_attention_backend(FA3.value)
    if any(layer.self_attn.processor._attention_backend != FA3 for layer in model.layers):
        raise RuntimeError("FA3 was not installed on all video layers")
    _check_source(inspect.getfile(config.kernel_fn),
                  "cb46c3d89606305817ea20eb7b7cc9376b013eeabfd7637a328e7967e1d008d4")
    _probe_fa3(device)
    stats.update(attn_backend=FA3.value, attn_kernel_revision=FA3_REVISION)

    def reset():
        stats["sage_video_calls"] = 0

    reset()
    return reset


def _sample_reference(q, k, v):
    # Group four query heads per KV head. Only q contains sampled positions.
    rows = q.size(1)
    grouped = q.float().view(1, rows, 8, 4, 128).transpose(1, 2).flatten(2, 3)
    scores = (grouped @ k.float().transpose(1, 2).transpose(-1, -2)) * (128 ** -0.5)
    output = scores.softmax(-1) @ v.float().transpose(1, 2)
    return output.view(1, 8, rows, 4, 128).transpose(1, 2).reshape(1, rows, 32, 128)


@torch.inference_mode()
def _probe_sage(sage, device):
    rng = torch.Generator(device=device).manual_seed(20261217)
    for nq, nk in ((131, 198), (28520, 28587), (28520, 31353)):
        q, k, v = [torch.randn(1, n, h, 128, device=device, dtype=torch.bfloat16, generator=rng)
                   for n, h in ((nq, 32), (nk, 8), (nk, 8))]
        out = sage(q, k, v)
        if (out.shape != q.shape or out.dtype != q.dtype or out.device != q.device
                or not out.is_contiguous() or not torch.isfinite(out).all()):
            raise RuntimeError("Invalid output from the SageAttention preflight")
        rows = [0, 63, 64, nq // 2, nq - 2, nq - 1]
        ref = _sample_reference(q[:, rows], k, v)
        err = ((out[:, rows].float() - ref).norm() / ref.norm()).item()
        if not 0 <= err < 0.25:
            raise RuntimeError(f"SageAttention GQA preflight failed at {nq=} {nk=} {err=}")
        del q, k, v, out


def _install_dispatch(model, stats, sage):
    # Both the eager prefill and the compiled video layers call this module's
    # dispatch function. Keep the text pathway causal and unchanged.
    original = cosmos.dispatch_attention_fn
    original_context = model.cache_context
    active = None

    @torch.library.custom_op("cosmos3_h100::video_attention", mutates_args=(), device_types="cuda")
    def video_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if (active is None or q.ndim != 4 or q.shape[0] != 1 or q.shape[2:] != (32, 128)
                or k.shape != v.shape or k.shape[2:] != (8, 128) or k.shape[1] <= q.shape[1]
                or q.dtype != torch.bfloat16):
            raise RuntimeError("Expected a Cosmos3-Nano video attention call inside a CFG branch")
        result = sage(q, k, v)
        branch, i = active
        stats["sage_video_calls"] += 1
        stats["sage_by_step"][branch][i] += 1
        return result

    @video_op.register_fake
    def fake(q, k, v):
        return torch.empty_like(q, memory_format=torch.contiguous_format)

    def route(query, key, value, *, is_causal, enable_gqa, backend, parallel_config):
        if backend != FA3 or parallel_config is not None or not enable_gqa:
            raise RuntimeError("SageAttention requires the single-GPU FA3 GQA pathway")
        if is_causal:
            return original(query, key, value, is_causal=True, enable_gqa=True,
                            backend=FA3, parallel_config=None)
        return video_op(query, key, value)

    @contextmanager
    def context(name, **kwargs):
        nonlocal active
        if name not in ("cond", "uncond") or active is not None or kwargs["num_inference_steps"] != 24:
            raise RuntimeError("Expected serial CFG with 24 denoising steps")
        with original_context(name, **kwargs):
            active = name, kwargs["step_index"]
            try:
                yield
            finally:
                active = None

    def reset():
        stats.update(sage_video_calls=0, sage_by_step={b: [0] * 24 for b in ("cond", "uncond")})

    reset()
    model.cache_context = context
    cosmos.dispatch_attention_fn = route
    return reset


def install_sage(pipe, stats):
    """Use dense, noncausal SM90 SageAttention on every executed video layer."""
    from sageattention import core, sm90_compile

    model = pipe.transformer
    device = _check_model(model)
    if not core.SM90_ENABLED or any(layer.self_attn.processor._attention_backend != FA3 for layer in model.layers):
        raise RuntimeError("Install the SM90 extension and enable FA3 before SageAttention")
    _check_source(core.__file__, "1323da2dd363b2cfc16d45b9e803a677652f3a1b01c4456eb87ff1902c16b0c0")
    _check_source(sm90_compile.__file__, "e76b17ed213b41a6fba7cef3e3f0731ceb1669d852b90c6ca1a57e14c580035d")
    kernel = core.sageattn_qk_int8_pv_fp8_cuda_sm90

    def sage(q, k, v):
        return kernel(q, k, v, tensor_layout="NHD", is_causal=False, qk_quant_gran="per_thread",
                      smooth_k=True, pv_accum_dtype="fp32+fp32", return_lse=False)

    _probe_sage(sage, device)
    stats.update(sage_commit=SAGE_REVISION, sage_qk_quant_gran="per_thread")
    return _install_dispatch(model, stats, sage)
