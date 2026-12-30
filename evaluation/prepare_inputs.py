"""Project labeled development records onto the evaluator input schema."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("Input and output must be different files")
    with args.source.open(encoding="utf-8-sig") as source, args.destination.open("w", encoding="utf-8") as destination:
        for line in source:
            if line.strip():
                row = json.loads(line)
                destination.write(json.dumps({"id": row["id"], "question": row["question"]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
