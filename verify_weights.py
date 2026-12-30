"""Verify the SHA-256 of each weight file listed in the submission."""

import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = Path(__file__).with_name("weight-sha256.txt")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        path = args.weights_dir / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise SystemExit(f"SHA-256 mismatch: {path}")
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
