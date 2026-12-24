"""Regenerate the original CPU noise and check prompts, tokenizer and scheduler."""
import csv
import hashlib
import json
import os
from pathlib import Path

from replay import HERE, load, require

DATA = HERE.parent / "data"
REFERENCE = json.loads((HERE / "reference.json").read_text())
SHAPE = (1, 48, 31, 45, 80)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def panel():
    records = rows("inputs.csv")
    timings = load()
    require(len(records) == 49, "Expected one warm-up and 48 measured inputs")
    warmup = records[0]
    require((warmup["case"], warmup["seed"], warmup["card"]) == ("D1", "3407", "warmup"), "Warm-up")
    for r in records:
        require(digest(r["prompt"].encode()) == r["prompt_sha256"], "Prompt mismatch")
    for i, row in enumerate(records[1:]):
        ref = timings.pop((row["case"], int(row["seed"])))["B35"]
        require(all(row[k] == ref[k] for k in ("card", "prompt_sha256", "noise_sha256")), "Unpaired input")
        require(int(row["order"]) == i % 24 + 1 and row["card"] == "AB"[i // 24], "Wrong order")
    require(not timings, "Missing inputs")
    return records


def noise(row):
    import torch
    rng = torch.Generator(device="cpu").manual_seed(int(row["seed"]))
    x = torch.randn(SHAPE, generator=rng, dtype=torch.float32, device="cpu")
    require(digest(x.numpy().tobytes()) == row["noise_sha256"], "CPU noise mismatch for " + row["case"])
    return x


def check_sources(model, cosmos, optimized):
    import diffusers
    name = "Cosmos3-Nano-FP8" if optimized else "Cosmos3-Nano"
    for root, files in ((Path(diffusers.__file__).resolve().parent, REFERENCE["source_sha256"]),
                        (model, REFERENCE["configs"][name])):
        for path, expected in files.items():
            require(digest((root / path).read_bytes()) == expected, "Different source/config: " + path)
    data = json.loads((cosmos / REFERENCE["negative_path"]).read_text(encoding="utf-8"))
    if isinstance(data, list):
        data, = data
    negative = data if isinstance(data, str) else json.dumps(data)
    require(digest(negative.encode()) == REFERENCE["negative_sha256"], "Negative prompt mismatch")
    return negative


def prompt_args(pipe, row, negative):
    args = dict(prompt=row["prompt"], negative_prompt=negative, width=1280, height=720,
                num_frames=121, fps=24., add_duration_template=False, add_resolution_template=False)
    tokens = pipe.tokenize_prompt(**args)
    for name, ids in zip(("positive", "negative"), tokens, strict=True):
        require(digest(json.dumps(ids).encode()) == row[name + "_tokens_sha256"], "Tokenizer mismatch")
    return args


def scheduler(config):
    from diffusers import UniPCMultistepScheduler
    return UniPCMultistepScheduler.from_config(config, flow_shift=10., use_karras_sigmas=True)


def check_schedule(solver, steps):
    actual = {k: getattr(solver, k).cpu().tolist() for k in ("timesteps", "sigmas")}
    require(actual == REFERENCE["schedules"][str(steps)], "Schedule differs from the recorded run")


def check_blocklist(warmup):
    """Exercise the CPU text filter before loading the GPU models."""
    require(os.environ.get("HF_HUB_OFFLINE") == "1", "Set HF_HUB_OFFLINE=1 after downloading the assets.")
    from cosmos_guardrail.cosmos_guardrail import Blocklist

    try:
        safe, message = Blocklist().is_safe(warmup["prompt"])
    except LookupError as error:
        raise RuntimeError(
            "Guardrail could not read its NLTK data. Repeat setup step 2 with umask 077 "
            "and fresh, private HF_HUB_CACHE and offline HF_HOME directories."
        ) from error
    require(safe, f"Guardrail rejected the warm-up prompt: {message}")
    print("Guardrail blocklist passed on the D1 warm-up prompt.", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="Parent of both checkpoint directories")
    parser.add_argument("--cosmos", type=Path, help="Pinned NVIDIA Cosmos source tree")
    parser.add_argument("--check-blocklist", action="store_true",
                        help="Check the cached Guardrail blocklist offline using the D1 warm-up prompt")
    args = parser.parse_args()
    if bool(args.models) != bool(args.cosmos):
        parser.error("Provide both --models and --cosmos for the tokenizer checks")
    records = panel()
    if args.check_blocklist:
        check_blocklist(records[0])
    for row in records:
        noise(row)
    print("All 49 prompt and noise hashes match (including warm-up).", flush=True)
    if args.models:
        from types import SimpleNamespace
        from diffusers import Cosmos3OmniPipeline
        from transformers import Qwen2TokenizerFast
        for name in REFERENCE["configs"]:
            root = args.models / name
            negative = check_sources(root, args.cosmos, name.endswith("FP8"))
            tok = Qwen2TokenizerFast.from_pretrained(str(root / "text_tokenizer"), local_files_only=True)
            view = SimpleNamespace(text_tokenizer=tok, config=SimpleNamespace(default_use_system_prompt=True),
                                   video_resolution_template="", inverse_video_resolution_template="",
                                   llm_special_tokens={"eos_token_id": tok.eos_token_id,
                                                       "start_of_generation": tok.convert_tokens_to_ids("<|vision_start|>")})
            view.tokenize_prompt = Cosmos3OmniPipeline.tokenize_prompt.__get__(view)
            for row in records:
                prompt_args(view, row, negative)
            solver = scheduler(json.loads((root / "scheduler/scheduler_config.json").read_text()))
            for n in (24, 35):
                solver.set_timesteps(n, device="cpu")
                check_schedule(solver, n)
            print(name, "both token streams and both UniPC schedules match.")


if __name__ == "__main__":
    main()
