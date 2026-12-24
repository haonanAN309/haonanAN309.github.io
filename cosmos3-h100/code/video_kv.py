"""Per-branch prefill and compiled video-layer body from the measured adapters.

The caller supplies an initialized Cosmos3-Nano model and attention backend.
This module targets the Diffusers revision in README.md.
"""
import torch
from diffusers.models.transformers import transformer_cosmos3 as cosmos


def _rotate(x, cos, sin):
    return x * cos + cosmos._rotate_half(x) * sin


def _prefill(model, text, video, rope):
    """Run the normal first pass. Record the keys and values used by video."""
    cos, sin = rope[0].unsqueeze(1), rope[1].unsqueeze(1)
    pairs = []
    for layer in model.layers:
        attn = layer.self_attn
        key_norm = attn.k_norm_und_for_gen if attn.k_norm_und_for_gen is not None else attn.norm_k
        saved = {}
        # Hooks are removed on return from this single layer, even on error.
        def key_hook(_, inputs, output):
            saved["key"] = output

        def value_hook(_, inputs, output):
            saved["value"] = output.unflatten(-1, (-1, attn.head_dim))

        with key_norm.register_forward_hook(key_hook), attn.to_v.register_forward_hook(value_hook):
            text, video = layer(text, video, rope)
        pairs.append((_rotate(saved["key"], cos, sin), saved["value"]))
    return model.norm(text), model.norm_moe_gen(video), pairs


def _video_layer(layer, video, cos, sin, text_k, text_v):
    """The generation pathway only. Keep cache management outside Dynamo."""
    attn = layer.self_attn
    x = layer.input_layernorm_moe_gen(video)
    shape = (-1, attn.head_dim)
    q = attn.add_q_proj(x).unflatten(-1, shape)
    k = attn.add_k_proj(x).unflatten(-1, shape)
    v = attn.add_v_proj(x).unflatten(-1, shape)
    q = _rotate(attn.norm_added_q(q), cos, sin)
    k = _rotate(attn.norm_added_k(k), cos, sin)
    output = cosmos.dispatch_attention_fn(
        q.unsqueeze(0),
        torch.cat((text_k, k), dim=0).unsqueeze(0),
        torch.cat((text_v, v), dim=0).unsqueeze(0),
        is_causal=False,
        enable_gqa=True,
        backend=attn.processor._attention_backend,
        parallel_config=attn.processor._parallel_config,
    )
    residual = video + attn.to_add_out(output.squeeze(0).flatten(-2, -1))
    return residual + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(residual))


def _input_key(kwargs):
    if kwargs.get("sound_tokens") is not None or kwargs.get("action_tokens") is not None:
        return None
    noisy = kwargs.get("vision_noisy_frame_indexes")
    shapes = kwargs.get("vision_token_shapes")
    if not noisy or not shapes or len(shapes) != 1 or noisy[0].numel() != shapes[0][0]:
        return None
    # The pinned pipeline packs these immutable tensors once per branch.
    key = tuple(kwargs.get(k) for k in ("input_ids", "text_indexes", "position_ids"))
    return key if all(t is not None for t in key) else None
