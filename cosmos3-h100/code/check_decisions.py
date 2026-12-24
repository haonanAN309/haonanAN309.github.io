"""Recompute three development comparisons on the same eight inputs.

Each experiment has its own baseline measurements. Only the steps experiment
contains paired preference ratings. The windows experiment records two targeted
frame inspections. The gate experiment measures how often each branch reused
the previous step's update. None of these rows belong to the final evaluation.
"""
import csv
import math
from pathlib import Path
import re
from statistics import mean, median, stdev


DATA = Path(__file__).resolve().parents[1] / "data/decisions.csv"
# Rows give the experiment, steps, full layers at each end of a partial pass,
# partial passes per video (variable for gates), and windowed layer executions.
CONFIGS = {
    "AK26v":      ("windows", 26, 0, 0, 0),
    "Cache26":    ("windows", 26, 6, 16, 0),
    "Win11K26":   ("windows", 26, 0, 0, 1224),
    "Local11C26": ("windows", 26, 6, 16, 840),
    "Full24E2":   ("steps", 24, 2, 14, 0),
    "Full22E4":   ("steps", 22, 4, 12, 0),
    "D24":        ("gating", 24, 2, 14, 0),
    "G24T20":     ("gating", 24, 2, None, 0),
    "G24T50":     ("gating", 24, 2, None, 0),
}
# Published means and medians in seconds, rounded to the millisecond.
TIMES = {
    "AK26v": (64.474, 64.496), "Cache26": (53.816, 53.806),
    "Win11K26": (52.748, 52.805), "Local11C26": (45.880, 45.786),
    "Full24E2": (47.976, 47.979), "Full22E4": (47.071, 47.072),
    "D24": (48.112, 48.110), "G24T20": (55.187, 55.283), "G24T50": (48.077, 48.131),
}
PROBES = {"R33": ("stairs", "59-64"), "R15": ("coin", "27-32")}


def require(ok, context):
    if not ok:
        raise ValueError(f"Check failed for {context}")


def check(rows):
    groups = {tag: {} for tag in CONFIGS}
    inputs, references = {}, {}
    for r in rows:
        tag, case = r["tag"], r["case"]
        key = tag, case
        require(tag in groups and case not in groups[tag], key)
        batch, steps, edge, fixed, windows = CONFIGS[tag]
        require(r["experiment"] == batch and int(r["steps"]) == steps, key)
        require(r["card"] in ("A", "B") and int(r["seed"]) > 0, key)
        for name in ("baseline_s", "e2e_s"):
            require(math.isfinite(float(r[name])) and float(r[name]) > 0, key)
        for name in ("noise_sha256", "baseline_mp4_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", r[name]), key)
        identity = r["seed"], r["card"], r["noise_sha256"]
        ref = r["baseline_mp4_sha256"], r["baseline_s"]
        require(inputs.setdefault(case, identity) == identity, key)
        require(references.setdefault((batch, case), ref) == ref, key)

        # Each denoising step has two guidance passes. A gate can accept one
        # branch while recomputing the other. An accepted pass runs both ends.
        partial = int(r["partial_passes"])
        require(int(r["edge_layers"] or 0) == edge and int(r["window_layers"]) == windows, key)
        layers = 36 * (2 * steps - partial) + 2 * edge * partial
        require(int(r["executed_layers"]) == layers, key)
        if fixed is None:
            threshold = {"G24T20": 0.20, "G24T50": 0.50}[tag]
            require(float(r["gate_threshold"]) == threshold and int(r["gate_checks"]) == 14, key)
            require(0 <= partial == int(r["gate_hits"]) <= 14, key)
        else:
            require(partial == fixed and not any(r[k] for k in
                    ("gate_threshold", "gate_checks", "gate_hits")), key)

        vote = r["preference_vs_B35"]
        require(vote in ("Tie", "Worse") if batch == "steps" else vote == "", key)
        probe = r["frame_probe"], r["frames_zero_based"], r["jump_at_probe"]
        if batch == "windows" and case in PROBES:
            require(probe == (*PROBES[case], "yes" if windows else "no"), key)
        else:
            require(probe == ("", "", ""), key)
        groups[tag][case] = r
    require(len(inputs) == len({x[0] for x in inputs.values()}) ==
            len({x[2] for x in inputs.values()}) == 8, "eight distinct inputs")
    require(PROBES.keys() <= inputs.keys(), "frame inspections")
    for tag, group in groups.items():
        require(group.keys() == inputs.keys(), tag)
    return groups


def summarize(groups):
    print("Three development experiments, each with the same eight inputs.")
    print("Times are in seconds. Speedup divides each batch's baseline median by its candidate median.")
    for tag, group in groups.items():
        rows = list(group.values())
        times = [float(r["e2e_s"]) for r in rows]
        require((round(mean(times), 3), round(median(times), 3)) == TIMES[tag], tag)
        baseline = median(float(r["baseline_s"]) for r in rows)
        layers = mean(int(r["executed_layers"]) for r in rows)
        print(f"{tag:12} mean {mean(times):.3f} ± {stdev(times):.3f} SD, median {median(times):.3f}, "
              f"{baseline / median(times):.4f}×, mean video layers {layers:g}")
        if rows[0]["experiment"] == "windows":
            print("  Targeted frame checks only. Jump observed? " +
                  ", ".join(f"{r['frame_probe']} {r['jump_at_probe']}" for r in rows if r["frame_probe"]))
        elif rows[0]["experiment"] == "steps":
            losses = sum(r["preference_vs_B35"] == "Worse" for r in rows)
            require(losses == {"Full24E2": 2, "Full22E4": 5}[tag], tag)
            print(f"  Personal ratings against the same baseline clips. {losses} worse, {8-losses} tied.")
        elif rows[0]["gate_checks"]:
            hits = sum(int(r["gate_hits"]) for r in rows)
            checks = sum(int(r["gate_checks"]) for r in rows)
            require(hits == {"G24T20": 48, "G24T50": 112}[tag], tag)
            print(f"  Gate accepted {hits}/{checks} eligible passes.")
        else:
            print("  Fixed schedule, 14 partial passes per clip.")
    longer, shorter = groups["Full24E2"], groups["Full22E4"]
    delta = mean(float(longer[k]["e2e_s"]) - float(shorter[k]["e2e_s"]) for k in longer)
    require(round(delta, 3) == 0.906, "paired time difference")
    print(f"The 22-step configuration saved {delta:.3f} s on average over the 24-step configuration.")


if __name__ == "__main__":
    with DATA.open(encoding="utf-8", newline="") as stream:
        summarize(check(csv.DictReader(stream)))
