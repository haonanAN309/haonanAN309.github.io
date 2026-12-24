"""Fetch pinned public dependencies on request, or check the local checkpoint files."""
import argparse
import hashlib
import os
from pathlib import Path

from inputs import REFERENCE as REF
from replay import require


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_models(models):
    for name in REF["configs"]:
        files = {**REF["configs"][name], **REF["weights"][name]}
        for path, expected in files.items():
            require(checksum(models / name / path) == expected, "File mismatch: " + name + "/" + path)
        print(name, len(files), "configs, tokenizer files and weights verified.", flush=True)


def guard_files(name):
    if name.startswith("nvidia/"):
        return ["blocklist/*", "face_blur_filter/Resnet50_Final.pth"]
    return ["*.json", "*.safetensors", "merges.txt"]


def fetch(models):
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    # The guardrail package resolves its default model names offline via refs/main.
    # Limit those refs to a dedicated cache and preserve any existing different revision.
    require(os.environ.get("HF_HUB_CACHE"), "Set HF_HUB_CACHE to a dedicated benchmark cache")
    for repo, rev in REF["guards"].items():
        ref = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "refs" / "main"
        if ref.exists():
            require(ref.read_text().strip() == rev, "Use a separate clean benchmark cache")
        snapshot_download(repo, revision=rev, allow_patterns=guard_files(repo))
        ref.parent.mkdir(parents=True, exist_ok=True)
        if not ref.exists():
            with ref.open("x") as stream:
                stream.write(rev)
    for name, key in (("Cosmos3-Nano", "nano"), ("Cosmos3-Nano-FP8", "nano_fp8")):
        snapshot_download("nvidia/" + name, revision=REF[key], local_dir=models / name,
                          allow_patterns=["model_index.json", "transformer/*", "text_tokenizer/*",
                                          "scheduler/*", "sound_tokenizer/*", "vision_encoder/*", "vae/*"])


def check_cache():
    from huggingface_hub import snapshot_download
    for name, revision in REF["guards"].items():
        path = Path(snapshot_download(name, allow_patterns=guard_files(name), local_files_only=True))
        require(path.name == revision, "Unexpected cached guardrail revision for " + name)
    print("Both guardrail revisions match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="Download the two checkpoints and guardrails")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.models)
    check_cache()
    check_models(args.models)
