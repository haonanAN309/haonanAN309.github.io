"""Measured decoder loops with a small, explicit single-request driver.

Create one driver per video. Supply the model, live mixed-precision runtime,
video_kv module and its compiled _video_layer. The original run installed
the corresponding loop as the model's decoder stack inside each worker.
"""
import json
from pathlib import Path

import torch


L = 36
BRANCHES = ("cond", "uncond")
RECIPES = json.loads(Path(__file__).with_name("recipes.json").read_text(encoding="utf-8"))


def request(tag, model, rt, kv, run):
    """One serial CFG request. Return a forward closure and its live counters."""
    if tag not in ("AK35fa", "Full24E2") or len(model.layers) != L:
        raise ValueError("Expected a measured 36-layer optimized recipe")
    cfg = RECIPES[tag]
    n = cfg["steps"]
    edge = cfg.get("three", {}).get("edge", 0)
    reuse = cfg.get("three", {}).get("reuse", [])
    cached = True
    prefix, deltas, cache = {}, {}, {}
    branch = key = None
    count = 0
    stats = dict(textkv_prefill_layers=0, textkv_video_layers=0, textkv_reused_layers=0,
                 textkv_cond_hits=0, textkv_uncond_hits=0, three_skipped_layers=0,
                 three_sources={b: [] for b in BRANCHES})

    def ak35(text, video, rope):
        if not rt.active or video.dtype != torch.bfloat16 or torch.is_grad_enabled():
            raise RuntimeError("Expected a BF16 T2V denoising step in inference mode")
        if not cached:
            for layer in model.layers:
                text, video = run(layer, text, video, rope)
            return model.norm(text), model.norm_moe_gen(video)
        if key is None or branch is None:
            raise RuntimeError("Missing T2V prefix, refusing fallback")
        count = len(model.layers)
        stats["textkv_video_layers"] += count
        if rt.index == 0:
            text, video, pairs = kv._prefill(model, text, video, rope)
            cache[branch] = key, text, pairs
            stats["textkv_prefill_layers"] += count
            return text, video
        saved, text, pairs = cache[branch]
        if not all(x is y for x, y in zip(saved, key, strict=True)):
            raise RuntimeError("Prompt changed during a request, refusing stale text K/V")
        cos, sin = rope[2].unsqueeze(1), rope[3].unsqueeze(1)
        for layer, (k, v) in zip(model.layers, pairs, strict=True):
            video = run(layer, video, cos, sin, k, v)
        stats["textkv_reused_layers"] += count
        stats[f"textkv_{branch}_hits"] += 1
        return text, model.norm_moe_gen(video)

    def full24(text, video, rope):
        i = rt.index
        if key is None or not rt.active or torch.is_grad_enabled() or video.dtype != torch.bfloat16:
            raise RuntimeError('expected pure T2V inference')
        if i == 0:
            text, video, pairs = kv._prefill(model,text,video,rope)
            prefix[branch] = key,text,pairs
            stats['textkv_prefill_layers'] += L
            stats['textkv_video_layers'] += L
            return text,video
        old,text,pairs = prefix[branch]
        if not all(x is y for x,y in zip(old,key,strict=True)):
            raise RuntimeError('changed input inside one request')
        cos,sin = rope[2].unsqueeze(1),rope[3].unsqueeze(1)
        calls = 0
        for j,(layer,(k,v)) in enumerate(zip(model.layers,pairs,strict=True)):
            if j == edge:
                if i in reuse:
                    src,delta = deltas.pop(branch)
                    if src != i-1 or video.shape != delta.shape:
                        raise RuntimeError('stale residual')
                    video = (video.float()+delta).to(video.dtype)
                    stats['three_sources'][branch].append([src,i])
                    stats['three_skipped_layers'] += L-2*edge
                elif i+1 in reuse:
                    start = video.float()
            if i in reuse and edge <= j < L-edge:
                continue
            video = run(layer,video,cos,sin,k,v)
            calls += 1
            if j == L-edge-1 and i+1 in reuse:
                if branch in deltas:
                    raise RuntimeError('residual refresh before consumption')
                deltas[branch] = i, video.float().sub_(start)
        stats['textkv_video_layers'] += calls
        stats['textkv_reused_layers'] += calls
        stats[f'textkv_{branch}_hits'] += 1
        return text,model.norm_moe_gen(video)

    stack = full24 if tag == "Full24E2" else ak35

    def forward(name, packed_key, text, video, rope):
        nonlocal branch, key, count
        expected = count // 2, BRANCHES[count % 2]
        if (rt.index, name) != expected or count >= 2 * n or branch is not None:
            raise RuntimeError("Unexpected step or CFG branch")
        if packed_key is None or len(packed_key) != 3 or any(t is None for t in packed_key):
            raise ValueError("Expected three immutable packed input tensors")
        branch, key = name, packed_key
        try:
            result = stack(text, video, rope)
            if rt.index == n - 1:
                if name in deltas:
                    raise RuntimeError("Residual left over at final step")
                (prefix if tag == "Full24E2" else cache).pop(name)
            count += 1
            return result
        finally:
            branch = key = None

    return forward, stats
