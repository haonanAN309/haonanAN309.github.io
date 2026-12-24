"""Wire the measured video-layer code into one serial T2V pipeline."""
from contextlib import contextmanager
from functools import wraps

import torch
from diffusers.pipelines.cosmos import mixed_precision

import attention
import decoder
import engineering
import fast_io
import fast_vae
import fp8
import video_kv
from replay import require, work


def attach_decoder(model, rt, tag):
    steps = decoder.RECIPES[tag]["steps"]
    run = torch.compile(video_kv._video_layer, fullgraph=True, dynamic=True, backend=rt.backend)
    original = model.cache_context
    branch = key = forward = None

    @contextmanager
    def context(name, **kw):
        nonlocal branch, key
        require(branch is None and rt.active and kw["num_inference_steps"] == steps
                and kw["step_index"] == rt.index, "Unexpected guidance context")
        with original(name, **kw):
            branch = name
            try:
                yield
                require(key is not None, "Missing generation inputs")
            finally:
                branch = key = None

    def packed(module, args, kwargs):
        nonlocal key
        require(key is None and branch is not None, "Expected serial classifier-free guidance")
        key = video_kv._input_key(kwargs)

    def stack(text, video, rope):
        return forward(branch, key, text, video, rope)

    def reset():
        nonlocal forward
        require(branch is None, "Overlapping requests")
        rt.clear()
        forward, counts = decoder.request(tag, model, rt, video_kv, run)
        return counts

    model.cache_context = context
    model.register_forward_pre_hook(packed, with_kwargs=True)
    model._nano_textkv_installed = True
    model._run_decoder_stack = stack
    return reset


@torch.no_grad()
def install(pipe, tag):
    cfg = decoder.RECIPES[tag]
    full = tag == "Full24E2"
    required = {"fp8", "e1", "fa3", "fast_fp8", "compiled_kv", "guard_gpu", "uint8", "vae_pad", "vae_norm"}
    require(set(cfg["options"]) == required | ({"sage"} if full else set()), "Unknown configuration")
    model = pipe.transformer
    require(not model.training and not model.is_cache_enabled and model._cp_shard_fn is None
            and not hasattr(model, "_cosmos3_mixed_precision_runtime"), "Expected a fresh eval model")
    policy = mixed_precision.Cosmos3MixedPrecisionConfig.resolve(model)
    require(policy.enabled and policy.reasoner_policy == "high_precision", "Different FP8 policy")
    stats = {}
    fa_reset = attention.install_fa3(pipe, stats)

    @wraps(pipe.prepare_latents)
    def prepare(**kw):
        shape = engineering._geometry(pipe, kw)
        require(shape is not None, "Only a pure T2V request is supported")
        stats["e1_hits"] += 1
        return engineering._unconditioned(shape, kw)

    pipe.prepare_latents = prepare
    rt = fp8._Runtime(model, policy)
    require(rt.installed_counts == {"generation": 252, "reasoner": 252}, "Unexpected FP8 matrix count")
    model._cosmos3_mixed_precision_runtime = rt
    new_request = attach_decoder(model, rt, tag)
    resets = [fa_reset, fast_io.setup(pipe, stats, cfg), fast_vae.install(pipe, stats, cfg)]
    if full:
        resets.append(attention.install_sage(pipe, stats))
    expected = work(tag, cfg)
    n = cfg["steps"]
    trace = ["W8A16"]*3 + ["W8A8"]*(n-6) + ["W8A16"]*3
    counters = None

    def reset():
        nonlocal counters
        counters = new_request()
        stats["e1_hits"] = 0
        for fn in resets:
            fn()
        return stats

    def verify():
        require(not rt.active and rt.trace == pipe._mixed_precision_trace == trace, "Wrong FP8 schedule")
        require(rt.compiled == [360, expected["fast_fp8_scaled_mm_calls"] // 7]
                and rt.eager == [504, 0], "Unexpected compiled or eager calls")
        for k in ("three_skipped_layers", "textkv_prefill_layers", "textkv_reused_layers"):
            require(counters[k] == expected[k], "Wrong count: " + k)
        require(counters["textkv_video_layers"] == expected["executed_layers"], "Layer count mismatch")
        reuse = cfg.get("three", {}).get("reuse", [])
        for b in decoder.BRANCHES:
            require(counters["textkv_" + b + "_hits"] == n - 1, "Missing text prefix")
            require(counters["three_sources"][b] == [[i-1, i] for i in reuse], "Wrong residual source")
            if full:
                require(stats["sage_by_step"][b] == [4 if i in reuse else 36 for i in range(n)],
                        "Wrong per-step attention count")
        require(stats["sage_video_calls"] == expected["sage_video_calls"], "Wrong attention count")
        for k in ("e1_hits", "guard_text_hits", "guard_video_hits", "uint8_hits", "uint8_export_hits"):
            require(stats[k] == 1, "Missing pipeline stage: " + k)
        require(stats["guard_video_frames"] == 121 and stats["guard_gpu_hits"] == stats["guard_offload_skips"] == 2,
                "Incomplete guardrail execution")
        fast_vae.verify(stats, cfg)

    return reset, verify
