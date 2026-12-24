"""Check new runs against the reference and summarize only matched timing pairs."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median, stdev

import inputs
import replay
from replay import require, TAGS, STAGES


def fingerprints():
    table = inputs.rows("fingerprints.csv")
    lookup = {(r["tag"], r["case"], int(r["seed"])): r for r in table}
    expected = {(tag, *key) for key in replay.load() for tag in TAGS}
    require(len(table) == 144 and lookup.keys() == expected, "Incomplete reference fingerprints")
    for row in table:
        for name in ("decode_input_sha256", "mp4_sha256"):
            value = row[name]
            require(len(value) == 64 and len(bytes.fromhex(value)) == 32, "Invalid fingerprint")
    return lookup


def collect(folders):
    panel = replay.load()
    refs = fingerprints()
    results = {tag: {} for tag in TAGS}
    for folder in folders:
        with (folder / "timings.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows) in (1, 24), "Expected a completed single case or panel")
        require(len({(r["tag"], r["card"]) for r in rows}) == 1, "Mixed configurations in one run")
        for row in rows:
            key = row["case"], int(row["seed"])
            tag = row["tag"]
            require(tag in results and key in panel and key not in results[tag], "Unexpected or duplicate result")
            ref = panel[key][tag]
            for name in ("card", "prompt_sha256", "noise_sha256", "steps", "net_calls", "full_calls",
                         "partial_calls", "executed_layers", "three_skipped_layers", "textkv_prefill_layers",
                         "textkv_reused_layers", "fast_fp8_scaled_mm_calls", "sage_video_calls"):
                require(row[name] == ref[name], f"Unexpected {name} for {tag} {key}")
            for name in ("e2e_s", *STAGES):
                row[name] = float(row[name])
                require(math.isfinite(row[name]) and (row[name] > 0 or name == "other_s"), "Invalid time")
            require(abs(row["e2e_s"] - sum(row[s] for s in STAGES)) < 1e-6, "Stage sum mismatch")
            video = folder / f"{tag}_{key[0]}_{key[1]}.mp4"
            require(inputs.digest(video.read_bytes()) == row["mp4_sha256"], "Encoded file changed")
            for field in ("decode_input_sha256", "mp4_sha256"):
                same = row[field] == refs[(tag, *key)][field]
                require(int(row[field + "_match"]) == same, "Inconsistent match indicator")
                if not same:
                    print(f"Different {field} for {tag} {key}")
            results[tag][key] = row
    return results


def summarize(results, ci=False):
    baseline = results["B35"]
    require(baseline and any(results[t] for t in TAGS[1:]), "Include B35 and at least one optimized recipe")
    for tag, rows in results.items():
        if not rows:
            continue
        require(rows.keys() == baseline.keys(), f"{tag} and B35 must use exactly the same inputs")
        values = [r["e2e_s"] for r in rows.values()]
        n = len(values)
        times = f"{mean(values):.3f}" + (f" ± {stdev(values):.3f}" if n > 1 else "")
        print(f"{tag} n={n} mean {times} s, median {median(values):.3f} s")
        print("  " + "  ".join(f"{s}={mean(r[s] for r in rows.values()):.5f}" for s in STAGES))
        matches = [sum(int(r[k + "_match"]) for r in rows.values()) for k in ("decode_input_sha256", "mp4_sha256")]
        print(f"  Exact reference matches: VAE inputs {matches[0]}/{n}, encoded MP4s {matches[1]}/{n}")
        if tag == "B35":
            continue
        ratio = median(r["e2e_s"] for r in baseline.values()) / median(values)
        print(f"  Ratio of medians over {n} matched inputs: {ratio:.4f}×")
        if ci:
            require(n == 48, "Bootstrap requires both full panels")
            panel = {key: {"B35": baseline[key], tag: r} for key, r in rows.items()}
            for key, ref in replay.load().items():
                panel[key]["B35"]["category"] = ref["B35"]["category"]
            lo, hi = replay.interval(panel, tag)
            print(f"  95% interval [{lo:.4f}, {hi:.4f}]×")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--ci", action="store_true")
    args = parser.parse_args()
    summarize(collect(args.folders), args.ci)
