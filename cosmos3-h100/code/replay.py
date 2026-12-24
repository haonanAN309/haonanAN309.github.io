"""Verify the released timing table and recompute the single-H100 comparison."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
TAGS = ("B35", "AK35fa", "Full24E2")
STAGES = ("text_s", "latent_s", "denoise_s", "decode_s", "post_s", "export_s", "other_s")
BOOT_SEED, N_BOOT = 20261217, 10_000


def require(test, msg):
    if not test:
        raise ValueError(msg)


def work(tag, cfg):
    """Expected logical counts per video. The two CFG branches run serially."""
    n = cfg["steps"]
    opts = cfg["options"]
    recipe = cfg.get("three", {})
    reuse = recipe.get("reuse", [])
    edge = recipe.get("edge", 0)
    layers = [2 * edge if step in reuse else 36 for step in range(n)]
    total = 2 * sum(layers)
    prefill = 72 if "compiled_kv" in opts else 0
    # Each generation layer contains four attention and three MLP projections.
    fp8_calls = 2 * 7 * sum(layers[3:-3]) if "fast_fp8" in opts else 0
    return dict(steps=n, net_calls=2*n, full_calls=2*(n-len(reuse)), partial_calls=2*len(reuse),
                executed_layers=total, three_skipped_layers=2*n*36-total,
                textkv_prefill_layers=prefill, textkv_reused_layers=total-prefill if prefill else 0,
                fast_fp8_scaled_mm_calls=fp8_calls, sage_video_calls=total if "sage" in opts else 0)


def validated(rows, recipes):
    """Match the inputs across recipes before computing any summary."""
    require(set(recipes) == set(TAGS), "Unexpected run set")
    require(recipes["Full24E2"]["three"] == dict(
        keep=31, edge=2, reuse=list(range(7, 20, 2)), **{"global": "none"}),
        "Unexpected residual schedule or temporal window")
    expected = {tag: work(tag, recipes[tag]) for tag in TAGS}
    panel = defaultdict(dict)
    for row in rows:
        key = row["case"], int(row["seed"])
        tag = row["tag"]
        require(tag in TAGS and tag not in panel[key], f"Unexpected or duplicate run {key} {tag}")
        for name, count in expected[tag].items():
            require(int(row[name]) == count, f"Inconsistent {name} for {key} {tag}")
        times = {s: float(row[s]) for s in ("e2e_s", *STAGES)}
        require(all(math.isfinite(t) and t > 0 for t in times.values()), f"Invalid timing {key}")
        require(abs(times["e2e_s"] - sum(times[s] for s in STAGES)) < 1e-6, f"Stage sum {key}")
        panel[key][tag] = {**row, **times}

    require(len(panel) == 48 and len({s for _, s in panel}) == 48, "Expected 48 unique seeds")
    cases = defaultdict(list)
    for key, group in panel.items():
        require(set(group) == set(TAGS), f"Incomplete comparison {key}")
        for field in ("prompt_sha256", "noise_sha256", "category", "card"):
            require(len({r[field] for r in group.values()}) == 1, f"Mismatched {field} for {key}")
        cases[key[0]].append(group["B35"])
    for field, n in (("noise_sha256", 48), ("prompt_sha256", 24)):
        values = {g["B35"][field] for g in panel.values()}
        require(len(values) == n and all(re.fullmatch("[a-f0-9]{64}", s) for s in values),
                f"Invalid {field} coverage")
    for case, pair in cases.items():
        require(len(pair) == 2 and {r["card"] for r in pair} == {"A", "B"}, f"Seed split {case}")
        for field in ("prompt_sha256", "category"):
            require(pair[0][field] == pair[1][field], f"Prompt group {case}")
    sizes = Counter(pair[0]["category"] for pair in cases.values())
    require(len(sizes) == 6 and set(sizes.values()) == {4}, "Expected six groups of four prompts")
    return dict(panel)


def load():
    recipes = json.loads((HERE / "recipes.json").read_text(encoding="utf-8"))
    with (HERE / "timings.csv").open(encoding="utf-8", newline="") as f:
        return validated(csv.DictReader(f), recipes)


def interval(panel, tag):
    """Draw prompts within category. Each block keeps two seeds and both timings."""
    import numpy as np

    rng = np.random.default_rng(BOOT_SEED)
    groups = defaultdict(lambda: defaultdict(list))
    for (case, _), row in sorted(panel.items()):
        ref, candidate = row["B35"], row[tag]
        groups[ref["category"]][case].append((ref["e2e_s"], candidate["e2e_s"]))
    draws = []
    for prompts in groups.values():
        blocks = np.array(list(prompts.values()))
        n = len(blocks)
        draws.append(blocks[rng.integers(n, size=(N_BOOT, n))])
    medians = np.median(np.concatenate(draws, axis=1), axis=(1, 2))
    return np.percentile(medians[:, 0] / medians[:, 1], [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ci", action="store_true", help="include 95%% bootstrap intervals (NumPy)")
    args = parser.parse_args()
    panel = load()
    print("24 prompts × 2 seeds × 3 recipes. All input pairs and execution counts agree.")
    print("End-to-end seconds, sample SD and speedup from the ratio of medians")
    ref = [group["B35"]["e2e_s"] for group in panel.values()]
    for tag in TAGS:
        t = [group[tag]["e2e_s"] for group in panel.values()]
        result = f"{tag:10} {mean(t):7.3f} ± {stdev(t):.3f}   median {median(t):7.3f}"
        if tag != "B35":
            n = sum(a >= 3*b for a, b in zip(ref, t))
            result += f"   {median(ref)/median(t):.4f}×   {n}/48 at ≥3×"
            if args.ci:
                lo, hi = interval(panel, tag)
                result += f"   95% CI [{lo:.4f}, {hi:.4f}]×"
        print(result)

    print("\nStage means in seconds")
    print(f"{'Stage':12}" + "".join(f"{tag:>13}" for tag in TAGS))
    for stage in STAGES:
        means = [mean(group[tag][stage] for group in panel.values()) for tag in TAGS]
        print(f"{stage:12}" + "".join(f"{t:13.6f}" for t in means))


if __name__ == "__main__":
    main()
