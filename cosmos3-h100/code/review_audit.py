"""Match all subjective ratings to the released benchmark and count new issues."""

import csv
import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

import replay
from replay import require

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("semantics", "texture", "noise", "motion")
FIELDS = tuple(f"{side}_{m}" for m in METRICS for side in ("ref", "cand"))
VERDICTS = ("Better", "Tie", "Worse", "Unsure")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def prompt_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_reviews(panel, reviews):
    """Use all pairs for preference and only fully annotated pairs for defects."""
    expected = {"Full24E2": (4, 41, 1, 2), "AK35fa": (2, 40, 3, 3)}
    detailed = {"Full24E2": (4, 28, 1, 2), "AK35fa": (2, 9, 3, 3)}
    require(len(reviews) == 96, "Invalid review count")
    ratings = {}
    for tag, counts in expected.items():
        group = [r for r in reviews if r["tag"] == tag]
        require(len(group) == 48, f"Review count for {tag}")
        seen = set()
        for row in group:
            key = (row["case"], int(row["seed"]))
            require(key in panel and key not in seen, f"Missing or duplicate comparison {tag} {key}")
            seen.add(key)
            # replay.load has checked prompt, noise, category and card across all three runs.
            base = panel[key]["B35"]
            require(row["noise_sha256"] == base["noise_sha256"], f"Noise mismatch {tag} {key}")
            require(prompt_hash(row["prompt"]) == base["prompt_sha256"], f"Prompt mismatch {tag} {key}")
            require(row["category"] == base["category"], f"Category mismatch {tag} {key}")
            require(all(row[f] in ("", "ok", "issue", "unsure") for f in FIELDS),
                    f"Invalid rating {tag} {key}")
        complete = [r for r in group if all(r[f] for f in FIELDS)]
        for subset, totals in ((group, counts), (complete, detailed[tag])):
            votes = Counter(r["verdict"] for r in subset)
            require(votes == dict(zip(VERDICTS, totals)), f"Unexpected preference counts for {tag}")
        ratings[tag] = Counter(r["verdict"] for r in group)
        print(tag, dict(ratings[tag]), "fully annotated", len(complete))
        if tag == "Full24E2":
            shared = sum(r["verdict"] == "Tie" and any(
                r[f"ref_{k}"] == r[f"cand_{k}"] == "issue" for k in METRICS
            ) for r in complete)
            added = {k: sum(r[f"ref_{k}"] == "ok" and r[f"cand_{k}"] == "issue"
                            for r in complete) for k in METRICS}
            require(shared == 10 and list(added.values()) == [0, 0, 0, 1], "Detailed ratings")
            print("Shared issue in tied pairs", shared, "new issues", added)
    return ratings


def check_14():
    fast = read("data/development-14.csv")
    require(len(fast) == len({r["noise_sha256"] for r in fast}) == 96, "14-step input coverage")
    ratios = []
    for n in ("1", "2"):
        group = [r for r in fast if r["set"] == n]
        prompts = Counter(r["prompt_sha256"] for r in group)
        require(len(prompts) == 24 and set(prompts.values()) == {2}, f"14-step prompt groups {n}")
        require(len({r["seed"] for r in group}) == 48, f"14-step seeds {n}")
        require(len({(r["case"], r["prompt_sha256"]) for r in group}) == 24
                and len({r["case"] for r in group}) == 24, f"14-step prompt IDs {n}")
        for r in group:
            require((r["tag"], r["ref_steps"], r["cand_steps"], r["cand_net_calls"]) ==
                    ("AD14v", "35", "14", "24"), f"14-step configuration {n}")
            require(all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("noise_sha256", "prompt_sha256")),
                    f"14-step hashes {n}")
            require(all(0 < float(r[k]) < math.inf for k in ("ref_e2e_s", "cand_e2e_s")),
                    f"14-step timing {n}")
        ref, cand = (median(float(r[key]) for r in group) for key in ("ref_e2e_s", "cand_e2e_s"))
        print(f"14-step timing set {n}, medians {ref:.2f} vs {cand:.2f} s, {ref / cand:.4f}×")
        ratios.append(ref / cand)
    return ratios


if __name__ == "__main__":
    check_reviews(replay.load(), read("data/reviews.csv"))
    check_14()
