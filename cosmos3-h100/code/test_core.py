"""CPU checks for the measured decoder loops, FP8 projection and timing audit."""

import csv
import unittest
from types import SimpleNamespace

import torch

import decoder
import fp8
import replay


def toy(tag):
    """Use integer-valued BF16 inputs so every expected sum is exact."""
    rt = SimpleNamespace(active=True, index=0)
    model = SimpleNamespace(layers=range(36), norm_moe_gen=lambda x: x)
    keys = {b: tuple(torch.tensor(i) for i in range(3)) for b in decoder.BRANCHES}
    rope = (None, None, torch.zeros(1), torch.zeros(1))
    visited = []

    def run(layer, video, cos, sin, k, v):
        visited.append(layer)
        # The four edge layers and the middle have different step dependence.
        if layer in (0, 1, 34, 35):
            return video + 1 + rt.index % 3
        return video + k * (1 + rt.index % 2)

    def prefill(model, text, video, rope):
        for layer in model.layers:
            video = run(layer, video, None, None, text, None)
        return text, video, [(text, None)] * 36

    forward, stats = decoder.request(tag, model, rt, SimpleNamespace(_prefill=prefill), run)

    def step(i, branch):
        visited.clear()
        rt.index = i
        text = (1 if branch == "cond" else 2) if i == 0 else 99
        video = torch.tensor([i], dtype=torch.bfloat16)
        return forward(branch, keys[branch], text, video, rope)

    return step, stats, keys, visited


class CoreTests(unittest.TestCase):
    @torch.inference_mode()
    def test_branches_keep_their_own_prefix_and_previous_residual(self):
        for tag, n, reused in [("AK35fa", 35, 2448), ("Full24E2", 24, 1208)]:
            step, stats, _, visited = toy(tag)
            for i in range(n):
                partial = tag == "Full24E2" and i in (7, 9, 11, 13, 15, 17, 19)
                for k, branch in enumerate(("cond", "uncond"), 1):
                    text, video = step(i, branch)
                    self.assertEqual(text, k)
                    self.assertEqual(visited, [0, 1, 34, 35] if partial else list(range(36)))
                    src = i - 1 if partial else i
                    expected = i + 4 * (1 + i % 3) + 32 * k * (1 + src % 2)
                    self.assertEqual(video.item(), expected)
            self.assertEqual(stats["textkv_prefill_layers"], 72)
            self.assertEqual(stats["textkv_reused_layers"], reused)
            self.assertEqual(stats["textkv_video_layers"], 72 + reused)
            self.assertEqual(stats["three_skipped_layers"], 448 if n == 24 else 0)

    @torch.inference_mode()
    def test_reject_bad_order_and_changed_prefix(self):
        for tag in ("AK35fa", "Full24E2"):
            step, _, keys, _ = toy(tag)
            with self.assertRaisesRegex(RuntimeError, "branch"):
                step(0, "uncond")
            step(0, "cond")
            step(0, "uncond")
            keys["cond"] = tuple(x.clone() for x in keys["cond"])
            with self.assertRaisesRegex(RuntimeError, "changed"):
                step(1, "cond")

    @torch.inference_mode()
    def test_w8a16_and_w8a8_projection(self):
        # Independently known output with non-unit input and weight scales.
        x = torch.eye(16, dtype=torch.bfloat16) * 4
        src = SimpleNamespace(
            weight=torch.eye(16).to(torch.float8_e4m3fn),
            weight_quantizer=SimpleNamespace(amax=torch.tensor(224.), _scale=torch.tensor(0.5)),
            input_quantizer=SimpleNamespace(amax=torch.tensor(896.)),
        )
        counts = [0, 0]
        linear = fp8._Linear(src, True, counts)
        self.assertTrue(torch.equal(linear(x), x / 2))
        linear.use_fp8 = True
        self.assertTrue(torch.equal(linear(x), x / 2))
        self.assertEqual(counts, [1, 1])

    def test_panel_validation(self):
        self.assertEqual(len(replay.load()), 48)
        with (replay.HERE / "timings.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for change in ({"noise_sha256": "a" * 64}, {"executed_layers": 0}, {"e2e_s": 1}):
            with self.assertRaises(ValueError):
                replay.validated([{**rows[0], **change}, *rows[1:]], decoder.RECIPES)


if __name__ == "__main__":
    unittest.main()
