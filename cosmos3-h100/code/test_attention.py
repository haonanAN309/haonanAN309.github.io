"""Offline CPU checks of GQA, compiled routing and counters using stand-in kernels."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import attention as attn


class AttentionTests(unittest.TestCase):
    def test_reference(self):
        rng = torch.Generator().manual_seed(42)
        q, k, v = [torch.randn(1, n, h, 128, dtype=torch.bfloat16, generator=rng)
                   for n, h in ((7, 32), (73, 8), (73, 8))]
        keys, values = (t.float().repeat_interleave(4, 2).transpose(1, 2) for t in (k, v))
        ref = F.scaled_dot_product_attention(q.float().transpose(1, 2), keys, values)
        torch.testing.assert_close(attn._sample_reference(q, k, v), ref.transpose(1, 2), atol=1e-6, rtol=1e-5)

    @torch.inference_mode()
    def test_compiled_dispatch(self):
        model = SimpleNamespace(cache_context=lambda *a, **kw: nullcontext())
        stats = {}
        custom_op = torch.library.custom_op

        def cpu_op(*args, **kwargs):
            self.assertEqual(kwargs["device_types"], "cuda")
            return custom_op(*args, **dict(kwargs, device_types="cpu"))

        def fa3(q, k, v, **kwargs):
            return q + (1 if kwargs["is_causal"] else 2)

        def sage(q, k, v):
            return q + 3

        def both(q, k, v):
            params = dict(enable_gqa=True, backend=attn.FA3, parallel_config=None)
            text = attn.cosmos.dispatch_attention_fn(q, k, v, is_causal=True, **params)
            video = attn.cosmos.dispatch_attention_fn(q, k, v, is_causal=False, **params)
            return text, video

        with patch.object(attn.cosmos, "dispatch_attention_fn", fa3):
            with patch.object(torch.library, "custom_op", cpu_op):
                reset = attn._install_dispatch(model, stats, sage)
            run = torch.compile(both, fullgraph=True, dynamic=True, backend="eager")
            q = torch.zeros(1, 7, 32, 128, dtype=torch.bfloat16)
            for branch, size in (("cond", 71), ("uncond", 95)):
                k, v = [torch.zeros(1, size, 8, 128, dtype=q.dtype) for _ in range(2)]
                with model.cache_context(branch, step_index=7, num_inference_steps=24):
                    for _ in range(4):
                        text, video = run(q, k, v)
                        self.assertTrue((text == 1).all() and (video == 3).all())
                self.assertEqual(stats["sage_by_step"][branch][7], 4)
            self.assertEqual(stats["sage_video_calls"], 8)
            reset()
            self.assertEqual(stats["sage_video_calls"], 0)
            self.assertEqual(sum(map(sum, stats["sage_by_step"].values())), 0)


if __name__ == "__main__":
    unittest.main()
