"""Fetch a pinned public model snapshot into a local directory and verify its large files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

from common import sha256


def get_url(url, headers=None):
    return urlopen(Request(url, headers=headers or {}), timeout=45)


def download_ranges(url, final, size):
    scratch = final.with_name(final.name + ".parts")
    scratch.mkdir(exist_ok=True)
    chunk = 32 * 1024 * 1024

    def fetch(start):
        end = min(size, start + chunk) - 1
        part = scratch / f"{start:012}.part"
        expected = end - start + 1
        if part.exists() and part.stat().st_size == expected:
            return part
        for attempt in range(4):
            try:
                with get_url(url, {"Range": f"bytes={start}-{end}"}) as response, part.open("wb") as stream:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError("Download server returned the wrong byte range")
                    shutil.copyfileobj(response, stream, 1024 * 1024)
                if part.stat().st_size != expected:
                    raise OSError("Incomplete byte range")
                return part
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    partial = final.with_suffix(final.suffix + ".part")
    with ThreadPoolExecutor(max_workers=8) as pool, partial.open("wb") as stream:
        parts = list(pool.map(fetch, range(0, size, chunk)))
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, stream, 1024 * 1024)
    return partial, parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
        parser.error("Pass a full pinned commit hash")
    args.out.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{args.repo}/resolve/{args.revision}"
    with get_url(f"https://huggingface.co/api/models/{args.repo}/tree/{args.revision}") as response:
        files = json.load(response)
    small_paths = {
        "LICENSE", "README.md", "chat_template.jinja", "config.json", "generation_config.json",
        "merges.txt", "model.safetensors.index.json", "special_tokens_map.json", "tokenizer.json",
        "tokenizer.model", "tokenizer_config.json", "vocab.json",
    }
    for item in sorted(files, key=lambda item: item["path"].endswith(".safetensors")):
        name = item["path"]
        if item["type"] != "file" or "/" in name or ("\\" in name):
            continue
        if name not in small_paths and not name.endswith(".safetensors"):
            continue
        final = args.out / name
        digest = item.get("lfs", {}).get("oid")
        size = item["size"]
        if final.is_file() and final.stat().st_size == size and (not digest or sha256(final) == digest):
            continue
        url = f"{base}/{quote(name)}?download=true"
        parts = []
        if size > 64 * 1024 * 1024:
            print(f"Downloading {name} ({size:,} bytes)", flush=True)
            partial, parts = download_ranges(url, final, size)
        else:
            partial = final.with_suffix(final.suffix + ".part")
            with get_url(url) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        if partial.stat().st_size != size or (digest and sha256(partial) != digest):
            raise OSError(f"Size or SHA-256 mismatch for {name}")
        partial.replace(final)
        for part in parts:
            part.unlink()
        if parts:
            parts[0].parent.rmdir()
        print(f"Verified {name}", flush=True)
    (args.out / "revision.txt").write_text(f"{args.repo}\n{args.revision}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
