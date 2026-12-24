"""Generate videos on one isolated H100. Use a fresh process for each recipe and panel."""
import argparse
import csv
from functools import wraps
import json
import os
from pathlib import Path
from time import perf_counter

import inputs
from replay import TAGS, HERE, require, work

RECIPES = json.loads((HERE / "recipes.json").read_text())


def load_pipeline(model, tag):
    import torch
    from diffusers import Cosmos3OmniPipeline

    if tag != "B35":
        import modelopt.torch.quantization.backends.fp8_per_tensor_gemm
        from modelopt.torch.opt import enable_huggingface_checkpointing
        enable_huggingface_checkpointing()
    pipe = Cosmos3OmniPipeline.from_pretrained(
        str(model), dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    require(pipe.safety_checker is not None and not pipe.config.use_native_flow_schedule,
            "Expected the Cosmos guardrails and the UniPC pipeline")
    pipe.scheduler = inputs.scheduler(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe


class Timer:
    """Match the original CUDA event boundaries and synchronous wall clock."""
    def __init__(self, pipe, steps):
        import torch
        self.steps = steps
        self.events, self.counts, self.saved = {}, {}, {}
        self.event = torch.cuda.Event
        self.track(pipe, "prepare_latents", "latent")
        self.track(pipe, "_encode_video", "encode")
        self.track(pipe.transformer, "forward", "net", -1)
        self.track(pipe.scheduler, "step", "solver", steps)
        self.track(pipe.vae, "decode", "decode")
        self.track(pipe, "_apply_video_safety_check", "guard")

    def mark(self, name):
        event = self.events[name] = self.event(enable_timing=True)
        event.record()

    def track(self, obj, method, label, last=1):
        original = getattr(obj, method)

        @wraps(original)
        def timed(*args, **kw):
            i = self.counts.get(label, 0) + 1
            self.counts[label] = i
            if i == 1:
                self.mark(label + "0")
                if label == "net":
                    self.saved["initial"] = kw["vision_tokens"][0]
                elif label == "decode":
                    z = args[0] if args else kw["z"]
                    require(tuple(z.shape) == inputs.SHAPE, "Unexpected VAE input")
                    self.saved["latent"] = z.detach().clone()
            out = original(*args, **kw)
            if i == last:
                self.mark(label + "1")
            return out

        setattr(obj, method, timed)

    def begin(self):
        self.events.clear()
        self.counts.clear()
        self.saved.clear()

    def stages(self, start, export, end):
        t = {k: self.events["start"].elapsed_time(e) / 1000 for k, e in self.events.items()}
        parts = dict(text_s=t["latent0"], latent_s=t["latent1"] - t["latent0"],
                     denoise_s=t["solver1"] - t["net0"], decode_s=t["decode1"] - t["decode0"],
                     post_s=t["frames"] - t["decode1"], export_s=end - export)
        return dict(e2e_s=end-start, other_s=end-start-sum(parts.values()), **parts)


def run_one(pipe, timer, reset, verify, tag, row, negative, directory, refs):
    import av
    import torch
    import fast_io

    n = timer.steps
    x = inputs.noise(row)
    args = inputs.prompt_args(pipe, row, negative)
    args.update(num_inference_steps=n, guidance_scale=6., enable_sound=False, output_type="pil")
    key = tag, row["case"], row["seed"]
    path = directory / ("_".join(key) + ".mp4")
    timer.begin()
    print("Starting", *key, flush=True)
    with torch.inference_mode():
        torch.cuda.synchronize()
        start = perf_counter()
        timer.mark("start")
        stats = reset()
        res = pipe(**args, latents=x.to("cuda"))
        images = res.video
        if tag == "B35":
            require(len(images) == 121 and images[0].size == (1280, 720), "Invalid baseline frames")
        else:
            require(images.shape == (121, 720, 1280, 3) and str(images.dtype) == "uint8", "Invalid RGB frames")
        timer.mark("frames")
        export = perf_counter()
        fast_io.export_frames(images[:120], path, fps=24, quality=9, macro_block_size=1, stats=stats)
        torch.cuda.synchronize()
        end = perf_counter()
    times = timer.stages(start, export, end)
    inputs.check_schedule(pipe.scheduler, n)
    counts = timer.counts
    require(counts["solver"] == n and counts["net"] == 2*n and counts["latent"] == 1
            and counts["decode"] == counts["guard"] == 1 and counts.get("encode", 0) == int(tag == "B35"),
            "Unexpected number of model, solver, VAE or safety calls")
    first = timer.saved.pop("initial")
    require(torch.equal(first.cpu(), x.to(first.dtype)), "Model received the wrong initial noise")
    verify()
    latent = timer.saved.pop("latent")
    latent_sha = inputs.digest(latent.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    with av.open(str(path)) as stream:
        video, = stream.streams.video
        require(not stream.streams.audio and video.average_rate == 24 and
                (video.width, video.height) == (1280, 720) and sum(1 for _ in stream.decode(video)) == 120,
                "Unexpected encoded video format")
    record = dict(tag=tag, case=key[1], seed=key[2], card=row["card"], noise_sha256=row["noise_sha256"],
                  prompt_sha256=row["prompt_sha256"], **times, **work(tag, RECIPES[tag]),
                  decode_input_sha256=latent_sha, mp4_sha256=inputs.digest(path.read_bytes()))
    if row["card"] != "warmup":
        for field in ("decode_input_sha256", "mp4_sha256"):
            record[field + "_match"] = int(record[field] == refs[key][field])
        print(f"{key} {times['e2e_s']:.3f} s, VAE input match={record['decode_input_sha256_match']}, "
              f"encoded bytes match={record['mp4_sha256_match']}", flush=True)
        return record
    print(f"Warm-up finished in {times['e2e_s']:.2f} s (excluded).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path, help="Directory holding the checkpoint folders")
    parser.add_argument("--cosmos", required=True, type=Path, help="NVIDIA Cosmos source checkout")
    parser.add_argument("--tag", choices=TAGS, required=True)
    parser.add_argument("--panel", choices=("A", "B"), required=True, help="Input split, not a device index")
    parser.add_argument("--case", help="Run one case after warm-up, e.g. F03")
    parser.add_argument("--out", type=Path, required=True, help="New output directory for this process")
    args = parser.parse_args()
    tag = args.tag
    warmup, *measured = inputs.panel()
    selected = [r for r in measured if r["card"] == args.panel and (not args.case or r["case"] == args.case)]
    require(len(selected) == (1 if args.case else 24), "Unknown case or incomplete panel")
    refs = {(r["tag"], r["case"], r["seed"]): r for r in inputs.rows("fingerprints.csv")}
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    torch.set_grad_enabled(False)
    require(torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0),
            "Expose exactly one allocated H100 with CUDA_VISIBLE_DEVICES")
    model = args.models / ("Cosmos3-Nano" if tag == "B35" else "Cosmos3-Nano-FP8")
    negative = inputs.check_sources(model, args.cosmos, tag != "B35")
    args.out.mkdir(parents=True, exist_ok=False)
    print("Loading", tag, args.panel, torch.__version__, flush=True)
    pipe = load_pipeline(model, tag)
    if tag == "B35":
        reset, verify = dict, lambda: None
    else:
        from runtime import install
        reset, verify = install(pipe, tag)
    torch.cuda.synchronize()
    timer = Timer(pipe, RECIPES[tag]["steps"])
    with (args.out / "timings.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for row in [warmup, *selected]:
            record = run_one(pipe, timer, reset, verify, tag, row, negative, args.out, refs)
            if record:
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                stream.flush()


if __name__ == "__main__":
    main()
