"""Cross-check released tables, example metadata and the web report's chart data."""

import argparse
import json
import math
import re
from collections import defaultdict
from statistics import mean, median, stdev

import compare
import inputs
import replay
from replay import require
from review_audit import ROOT, check_14, check_reviews, prompt_hash, read


def close(actual, expected, label):
    require(math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-12),
            f"{label}: got {actual}, expected {expected}")


def positive(value):
    seconds = float(value)
    require(0 < seconds < math.inf, "Invalid timing")
    return seconds


def one_per_input(rows):
    result = {(r["case"], int(r["seed"])): r for r in rows}
    require(len(result) == len(rows), "Duplicate case and seed in a group")
    return result


def check_breakdown(panel, chart, ci):
    """Recompute all 16 stage rows and both sets of chart bars."""
    rows = read("data/breakdown.csv")
    table = {(r["candidate"], r["stage"]): r for r in rows}
    require(len(table) == len(rows) == 16, "Stage table coverage")
    for stage in ("e2e_s", *replay.STAGES):
        vals = {tag: [g[tag][stage] for g in panel.values()] for tag in replay.TAGS}
        ref = vals["B35"]
        for tag, candidate in vals.items():
            m, sd = chart["stages"][stage][tag]
            close(m, mean(candidate), f"{tag} {stage} chart mean")
            close(sd, stdev(candidate), f"{tag} {stage} chart SD")
            if tag == "B35":
                continue
            row = table[tag, stage]
            require(row["reference"] == "B35" and int(row["n"]) == len(panel), "Stage reference")
            expected = dict(ref_mean_s=mean(ref), ref_sd_s=stdev(ref),
                            cand_mean_s=mean(candidate), cand_sd_s=stdev(candidate),
                            ref_minus_cand_s=mean(ref) - mean(candidate),
                            ref_median_s=median(ref), cand_median_s=median(candidate),
                            ratio_of_means=mean(ref) / mean(candidate),
                            ratio_of_medians=median(ref) / median(candidate))
            if stage == "e2e_s":
                if ci:
                    expected["ci95_low"], expected["ci95_high"] = replay.interval(panel, tag)
                ratio = expected["ratio_of_medians"]
                at_three = sum(x >= 3*y for x, y in zip(ref, candidate))
                print(f"{tag} ratio of medians {ratio:.4f}×, {at_three}/48 at ≥3×")
            for key, value in expected.items():
                close(row[key], value, f"{tag} {stage} {key}")
    recipes = json.loads((ROOT / "code/recipes.json").read_text(encoding="utf-8"))
    require(chart["reuse"] == recipes["Full24E2"]["three"]["reuse"], "Layer reuse chart")


def check_split(panel):
    """Compare the published development inputs with the final evaluation."""
    hashes = ("prompt_sha256", "noise_sha256")
    final = {k: {g["B35"][k] for g in panel.values()} for k in hashes}
    # The local-attention table identifies all 24 prompts used in the two development
    # batches. The separate compiler comparison publishes only the noise hashes.
    for name in ("development-12", "development-14", "development-reviews", "fp8-compile"):
        fields = hashes[1:] if name == "fp8-compile" else hashes
        for row in read(f"data/{name}.csv"):
            for field in fields:
                require(re.fullmatch("[a-f0-9]{64}", row[field]), f"Invalid {field} in {name}")
                require(row[field] not in final[field], f"Reused final {field} in {name}")


def check_development(chart):
    groups = defaultdict(list)
    for row in read("data/development.csv"):
        groups[row["batch"], row["tag"]].append(row)
    order = [("I", "B35"), ("I", "AK35fa"), ("I", "AK35v"), ("I", "AK24v"),
             ("II", "B35"), ("II", "Full24E2"), ("I", "Local11C26")]
    require(set(groups) == set(order), "Development group coverage")
    baseline = one_per_input(groups["I", "B35"])
    require(len(baseline) == len({k[0] for k in baseline}) == 24, "Development prompts")
    require(len({r["noise_sha256"] for r in baseline.values()}) == 24, "Development noise")
    for (batch, tag), (label, avg, speedup) in zip(order, chart["development"], strict=True):
        group = one_per_input(groups[batch, tag])
        ref = one_per_input(groups[batch, "B35"])
        require(group.keys() == ref.keys() == baseline.keys() and tag == label, f"{batch} {tag}")
        for k, row in group.items():
            for field in ("noise_sha256", "card"):
                require(row[field] == baseline[k][field], f"Development {field} {batch} {tag} {k}")
            close(row["ref_s"], ref[k]["e2e_s"], f"Reference time {batch} {tag} {k}")
        times = [positive(r["e2e_s"]) for r in group.values()]
        ratio = median(positive(r["e2e_s"]) for r in ref.values()) / median(times)
        close(avg, mean(times), f"Development mean {batch} {tag}")
        close(speedup, ratio, f"Development ratio {batch} {tag}")
        print(f"Development {batch} {tag} mean {mean(times):.2f} s, {ratio:.3f}×")

    compiler = one_per_input(read("data/fp8-compile.csv"))
    require(len(compiler) == len({r["noise_sha256"] for r in compiler.values()}) == 12,
            "FP8 comparison size")
    for k, row in compiler.items():
        if k in baseline:
            require(row["noise_sha256"] == baseline[k]["noise_sha256"], f"FP8 input {k}")
    compiler_means = []
    for tag in ("Stock35", "Map35", "FE35", "FC35"):
        seconds = mean(positive(r[tag + "_s"]) for r in compiler.values())
        compiler_means.append(seconds)
        print(f"FP8 {tag} mean {seconds:.2f} s")

    local = one_per_input(groups["I", "Local11C26"])
    ratings = one_per_input(read("data/development-reviews.csv"))
    require(local.keys() == ratings.keys(), "Local attention review coverage")
    for k, row in ratings.items():
        require(row["tag"] == "Local11C26" and row["noise_sha256"] == local[k]["noise_sha256"],
                f"Local attention pair {k}")
        require((row["ref_noise"], row["cand_noise"]) == ("ok", "issue"), f"Noise rating {k}")
    require(sorted(r["verdict"] for r in ratings.values()) == ["Tie"] + ["Worse"] * 23,
            "Local attention preferences")
    print("Local attention: 24 new noise/flicker ratings, 23 baseline preferences")

    short = one_per_input(read("data/development-12.csv"))
    # Two distinct prompts used the same seed in this early screen.
    require(len(short) == len({r["prompt_sha256"] for r in short.values()}) == 3,
            "12-step comparison size")
    for r in short.values():
        require((r["tag"], r["ref_steps"], r["cand_steps"], r["cand_net_calls"]) ==
                ("AD12", "35", "12", "21"), "12-step configuration")
        positive(r["ref_e2e_s"])
        positive(r["cand_e2e_s"])
    return local, ratings, short, compiler_means


def check_clips(chart, panel, reviews, local, ratings, short):
    judged = one_per_input([r for r in reviews if r["tag"] == "Full24E2"])
    require(set(chart["clips"]) == {"turbine", "i11", "winch", "arch", "rain", "robot", "stairs"},
            "Example selection")
    for name, clip in chart["clips"].items():
        k = clip["id"], clip["seed"]
        if name == "stairs":
            record = ratings[k]
            times = local[k]["ref_s"], local[k]["e2e_s"]
            require(record["verdict"] == "Worse", "Staircase preference")
        elif name == "robot":
            record = short[k]
            times = record["ref_e2e_s"], record["cand_e2e_s"]
            print(f"Gripper example only: {float(times[0])/float(times[1]):.2f}×")
        else:
            record = panel[k]["Full24E2"]
            times = panel[k]["B35"]["e2e_s"], record["e2e_s"]
            require(clip["verdict"] == judged[k]["verdict"], f"{name} preference")
        require(prompt_hash(clip["prompt"]) == record["prompt_sha256"], f"{name} prompt")
        require(clip["noise"] == record["noise_sha256"], f"{name} noise")
        for actual, expected in zip(clip["seconds"], times, strict=True):
            close(actual, expected, f"{name} time")


def check_profile():
    """One warmed diagnostic step. Sum device kernels only, excluding copies and memset."""
    rows = read("data/profile.csv")
    require(len(rows) == 8, "Profile coverage")
    for branch in ("cond", "uncond"):
        sample = {r["family"]: r for r in rows if r["branch"] == branch}
        require(set(sample) == {"scaled_mm_linked", "sage_qk_int8_sv_f8", "mm_linked", "other"},
                "Kernel families")
        for r in sample.values():
            require((r["tag"], r["step"], r["video_tokens"]) == ("AK35v", "5", "28520"),
                    "Unexpected profile")
        gemm, attn = sample["scaled_mm_linked"], sample["sage_qk_int8_sv_f8"]
        require(int(gemm["calls"]) == 252 and int(attn["calls"]) == 36, "Kernel counts")
        # Two square projections, key and value projections, three feed-forward projections.
        # A fused multiply-add counts as two floating-point operations.
        flops = 2 * int(gemm["video_tokens"]) * 36 * (2*4096**2 + 2*4096*1024 + 3*4096*12288)
        gemm_us = positive(gemm["total_us"])
        attn_us = positive(attn["total_us"])
        total_us = sum(positive(r["total_us"]) for r in sample.values())
        if branch == "cond":
            labels = (f"{gemm_us/1000:.2f} ms", f"{flops/gemm_us/1e6:,.0f} TFLOP/s",
                      f"{attn_us/1000:.1f}", f"{total_us/1000:.1f} ms", f"{attn_us/total_us:.0%}")
        print(f"Step 5 {branch}: FP8 {gemm_us/1000:.2f} ms, {flops/gemm_us/1e6:,.1f} TFLOP/s. "
              f"Video attention {attn_us/1000:.1f} of {total_us/1000:.1f} ms ({attn_us/total_us:.1%})")
    return labels


def check_experiments():
    import check_decisions
    data = check_decisions.check(read("data/decisions.csv"))
    check_decisions.summarize(data)
    selected = read("data/compile-trace.csv")
    require({x["tag"] for x in selected} == {"Map35", "FC35"}, "Trace configurations")
    for tag, total in (("Map35", 5098), ("FC35", 1210)):
        records = [r for r in selected if r["tag"] == tag]
        require(len({r["kernel"] for r in records}) == len(records), "Repeated kernel name")
        for r in records:
            positive(r["total_us"])
            require((r["case"], r["seed"], r["branch"], r["step"]) ==
                    ("D1", "3407", "cond", "5") and int(r["calls"]) > 0, "Trace context")
        require(sum(int(x["calls"]) for x in records) == total, "Kernel launch count")
        require(sum(int(x["calls"]) for x in records if x["family"] == "scaled_mm_linked") == 252,
                "FP8 matrix count")
        if tag == "FC35":
            fused = [r["kernel"] for r in records if r["family"] == "triton_fused"
                     and "clamp_div" in r["kernel"] and "_to_copy" in r["kernel"]]
            require(all(any(op in name for name in fused) for op in ("rsqrt", "silu")), "Fusion trace")
    require(all(float(r["FE35_s"]) > float(r["Map35_s"]) for r in read("data/fp8-compile.csv")),
            "Eager comparison")
    print("Development traces and matched cases agree.")
    return data


def check_site(panel, chart, compiler, fast, profile, data):
    """Also check printed labels when run in the full site, including the PDF source."""
    if not (ROOT / "index.html").is_file():
        print("Standalone code package. HTML checks apply to the full site.")
        return

    def text(name):
        return (ROOT / name).read_text(encoding="utf-8")

    def labels(source, *values):
        for label in values:
            require(label in source, f"Missing report value {label}")

    page, handout, js = map(text, ("index.html", "summary.html", "report.js"))
    def seconds(tag, statistic=mean):
        return statistic(float(row["e2e_s"]) for row in data[tag].values())
    for source in (handout, page):
        labels(source, f"{seconds('Full24E2') - seconds('Full22E4'):.2f} s")
    for tag, records in data.items():
        stat = median if tag in ("D24", "G24T20", "G24T50") else mean
        places = 3 if next(iter(records.values()))["experiment"] == "windows" else 2
        labels(page, f"{seconds(tag, stat):.{places}f} s")
        if tag.startswith("Full"):
            losses = sum(r["preference_vs_B35"] == "Worse" for r in records.values())
            for source in (handout, page):
                labels(source, f"{losses} of {len(records)}")
        if tag in ("G24T20", "G24T50"):
            hits = sum(int(row["gate_hits"]) for row in records.values())
            labels(page, f"{hits} of 112" if hits < 112 else "all 112")
    weights = 2 * 36 * (2*4096**2 + 2*4096*1024 + 3*4096*12288)
    labels(page, f"{weights * 2 / 2**30:.1f} GiB")
    dense, reuse = seconds("AK26v"), seconds("Cache26")
    labels(page, "5,098", "1,210", f"{dense - reuse:.3f} s")
    require(round(round(dense, 3) - round(reuse, 3), 3) == round(dense - reuse, 3),
            "Displayed window timings do not reproduce the saving")
    m = [median(r[t]["e2e_s"] for r in panel.values()) for t in replay.TAGS]
    ratios = [m[0] / x for x in m]
    labels(js, json.dumps([f"{x:.2f}×" for x in ratios], ensure_ascii=False))
    labels(handout, json.dumps([f"{x:.3f}" for x in ratios]))
    stages = chart["stages"]
    ref, opt = (stages["e2e_s"][t][0] for t in ("B35", "Full24E2"))
    saved = stages["denoise_s"]["B35"][0] - stages["denoise_s"]["Full24E2"][0]
    bounds = next(r for r in read("data/breakdown.csv")
                  if r["stage"] == "e2e_s" and r["candidate"] == "Full24E2")
    ci = f"{float(bounds['ci95_low']):.4f}–{float(bounds['ci95_high']):.4f}×"
    for source in (page, handout):
        labels(source, f"{ratios[-1]:.2f}×", f"{ratios[-1]:.3f}×", f"{ref:.2f}", f"{opt:.2f}",
               f"{m[0]:.3f}", f"{m[-1]:.3f}", ci,
               f"{ref/stages['denoise_s']['B35'][0]:.2f}×", f"{compiler[0]-compiler[1]:.1f} s",
               f"{compiler[2]:.2f} s", f"{compiler[3]:.2f} s")
    # Each displayed breakdown should sum to the independently rounded total.
    for tag in replay.TAGS:
        total = stages["e2e_s"][tag][0]
        denoise, decode = (stages[k][tag][0] for k in ("denoise_s", "decode_s"))
        groups = (denoise, decode, total - denoise - decode)
        detail = (stages[k][tag][0] for k in replay.STAGES)
        require(round(sum(round(v, 3) for v in groups), 2) == round(total, 2),
                f"{tag} summary sum at displayed precision")
        require(round(sum(round(v, 6 if v < 0.001 else 4) for v in detail), 4) == round(total, 4),
                f"{tag} stage sum at displayed precision")
    contribution = f"{saved / (ref - opt):.1%} of the {ref - opt:.2f} s saved"
    readme = text("README.md")
    for source in (page, handout, readme):
        labels(source, f"{stages['denoise_s']['B35'][0]:.3f} s")
    for source in (page, readme):
        labels(source, contribution)
    # Check each displayed pair of medians together with its speedup.
    runs14 = read("data/development-14.csv")
    for group, speedup in enumerate(fast, start=1):
        runs = [r for r in runs14 if r["set"] == str(group)]
        base14, opt14 = (median(float(r[k]) for r in runs) for k in ("ref_e2e_s", "cand_e2e_s"))
        labels(page, f"{base14:.3f} s to {opt14:.3f} s ({speedup:.3f}×)")
        require(f"{round(base14, 3) / round(opt14, 3):.3f}" == f"{speedup:.3f}",
                "Displayed 14-step medians do not reproduce the speedup")

    votes = chart["votes"]["Full24E2"]
    for key, label in (("Better", "better"), ("Tie", "tied"), ("Worse", "worse"),
                       ("Unsure", "inconclusive")):
        labels(handout, f"{votes[key]} {label}")
    individual = [g["B35"]["e2e_s"] / g["Full24E2"]["e2e_s"] for g in panel.values()]
    span = f"{min(individual):.2f}× to {max(individual):.2f}×"
    labels(text("code/README.md"), span)
    labels(page, f"{votes['Better'] + votes['Tie']} of 48", span,
           f"{ref-opt:.2f}", f"{stages['e2e_s']['AK35fa'][0]:.2f}", *profile,
           *(f"{x:.2f}" for x in compiler))
    ablation = [x[1] for x in chart["development"]]
    labels(page, f"{ablation[1]-ablation[2]:.2f}", f"{ablation[2]-ablation[3]:.2f}",
           f"{ablation[3]:.2f}", f"{ablation[5]:.2f}")
    a, b = chart["clips"]["robot"]["seconds"]
    labels(page, f"{stages['denoise_s']['AK35fa'][0]:.3f} s")
    labels(handout, "FlashAttention-3", "SageAttention", "text keys and values",
           f"{2*35*36:,}", f"{2*24*36:,}", f"{2*(17*36+7*4):,}")
    labels(handout, "4×", 'src="media/arch.jpg"', 'src="media/turbine.jpg"')
    require(chart["clips"]["arch"]["verdict"] == "Tie" and
            chart["clips"]["turbine"]["verdict"] == "Worse", "Illustrated outcomes")
    # The three repeated times must come from Figure 1. Only two variants were development-only.
    path = re.findall(r'<li data-recipe="([^"]+)" data-batch="([^"]+)"', page)
    expected = [("B35", "final"), ("AK35fa", "final"), ("AK35v", "I"),
                ("AK24v", "I"), ("Full24E2", "final")]
    require(path == expected, "Method timings must use the correct runs in order")
    require([tag for tag, batch in path if batch == "final"] == list(replay.TAGS),
            "Method and Figure 1 configuration order")
    labels(page, *(f"{ablation[i]:.2f} s" for i in (1, 2, 3, 4, 5)),
           "24 prompts × 2 seeds", "48 held-out inputs", "On 24 development inputs")
    labels(handout, "48 held-out inputs")
    labels(js, "stages.e2e_s[tag]", "run.batch === batch && run.tag === tag")
    labels(js, f"{a/b:.2f}×", f"{chart['development'][-1][-1]:.3f}×")
    print("Headline, speedup labels, development results and PDF source agree.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ci", action="store_true", help="also reproduce both bootstrap intervals with NumPy")
    args = parser.parse_args()
    text = (ROOT / "data/report.js").read_text(encoding="utf-8")
    chart = json.loads(text.removeprefix("window.REPORT = ").strip().removesuffix(";"))
    panel = replay.load()
    inputs.panel()
    compare.fingerprints()
    print("The input manifest and 144 pairs of output fingerprints cover the recorded runs.")
    reviews = read("data/reviews.csv")
    require(check_reviews(panel, reviews) == chart["votes"], "Preference chart")
    check_breakdown(panel, chart, args.ci)
    check_split(panel)
    fast = check_14()
    local, ratings, short, compiler = check_development(chart)
    check_clips(chart, panel, reviews, local, ratings, short)
    profile = check_profile()
    check_site(panel, chart, compiler, fast, profile, check_experiments())
    print("Tables, chart data and seven example records agree.")


if __name__ == "__main__":
    main()
