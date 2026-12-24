"""Optional offline CPU comparison against a tiny random Diffusers decoder."""

import torch
from diffusers import Cosmos3OmniTransformer

import video_kv


@torch.inference_mode()
def check():
    torch.manual_seed(3407)
    model = Cosmos3OmniTransformer(
        num_hidden_layers=2, hidden_size=512, num_attention_heads=4,
        num_key_value_heads=1, vocab_size=64, intermediate_size=768,
    ).eval().bfloat16()
    dim = model.layers[0].self_attn.head_dim

    def rope(rows):
        angles = torch.randn(rows, dim // 2).repeat(1, 2)
        return angles.cos().bfloat16(), angles.sin().bfloat16()

    for length in (5, 11):
        text = torch.randn(length, 512).bfloat16()
        first, second = torch.randn(2, 9, 512).bfloat16()
        rotary = (*rope(length), *rope(9))
        cached_text, _, pairs = video_kv._prefill(model, text, first, rotary)
        ref_text, ref_video = model._run_decoder_stack(text, second, rotary)
        result = second
        for layer, (k, v) in zip(model.layers, pairs, strict=True):
            result = video_kv._video_layer(
                layer, result, rotary[2].unsqueeze(1), rotary[3].unsqueeze(1), k, v
            )
        torch.testing.assert_close(cached_text, ref_text, atol=0, rtol=0)
        torch.testing.assert_close(model.norm_moe_gen(result), ref_video, atol=0, rtol=0)
    print("Both cached prefixes match full BF16 CPU recomputation.")


if __name__ == "__main__":
    check()
