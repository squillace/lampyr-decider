#!/usr/bin/env python3
"""Download a pinned NLI ONNX export from Hugging Face into a model directory.

Writes model.onnx, tokenizer.json, config.json and manifest.json. Used by Dockerfile.rootfs at
build time and by `just model` for running the service outside Lampyr. Standard library only.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request

DEFAULTS = {
    "repo": "MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33",
    "revision": "c07f66d9cbf781191bee66edfe8ad7856f045781",
    "file": "onnx/model_quantized.onnx",
    "sha256": "534df3a88f340b6d5f3ebf31d522b2aa03520b70bd9291ab0724cf15d7b28001",
}


def download(url: str, destination: str) -> str:
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "lampyr-decider/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, tempfile.NamedTemporaryFile(
            dir=os.path.dirname(destination), delete=False) as tmp:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            tmp.write(chunk)
    shutil.move(tmp.name, destination)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULTS["repo"])
    parser.add_argument("--revision", default=DEFAULTS["revision"], help="commit sha; pin it for reproducible builds")
    parser.add_argument("--file", default=DEFAULTS["file"], help="ONNX file inside the repo")
    parser.add_argument("--sha256", default=DEFAULTS["sha256"], help="expected sha256 of the ONNX file ('' to skip)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    base = f"https://huggingface.co/{args.repo}/resolve/{args.revision}"
    hashes = {}
    for source, target in ((args.file, "model.onnx"), ("tokenizer.json", "tokenizer.json"), ("config.json", "config.json")):
        print(f"fetching {args.repo}@{args.revision[:12]}/{source}", file=sys.stderr)
        hashes[target] = download(f"{base}/{source}", os.path.join(args.out, target))
    if args.sha256 and hashes["model.onnx"] != args.sha256:
        print(f"sha256 mismatch for {args.file}: got {hashes['model.onnx']}, expected {args.sha256}", file=sys.stderr)
        return 1
    with open(os.path.join(args.out, "manifest.json"), "w") as manifest:
        json.dump({"repo": args.repo, "revision": args.revision, "file": args.file, "sha256": hashes}, manifest, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
