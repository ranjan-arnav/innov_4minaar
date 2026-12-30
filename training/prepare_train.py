"""Rebuild the team's Experiment 4 traces or a balanced continuation curriculum."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re


def annotate(solution):
    def position(letter):
        return ord(letter) - ord("A") + 1

    solution = re.sub(r"\b([A-Z])->([A-Z])(?= \([+-]\d+\))",
                      lambda m: f"{m[1]}{position(m[1])}->{m[2]}{position(m[2])}", solution)
    return re.sub(r"\b([A-Z])([+-]\d+)=([A-Z])\b",
                  lambda m: f"{m[1]}{position(m[1])}{m[2]}={m[3]}{position(m[3])}", solution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Official train.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--continuation", action="store_true")
    profile.add_argument("--balanced-hard", action="store_true", help="Give every family the same difficulty mix")
    parser.add_argument("--hard-quota", type=int, default=384)
    parser.add_argument("--rehearsal-quota", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.hard_quota, args.rehearsal_quota) < 1:
        parser.error("Curriculum quotas must be positive")
    with args.train.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    weak_families = {"coding", "scheduling", "seating", "calendar"}
    rng = random.Random(args.seed)
    if args.continuation or args.balanced_hard:
        strata = defaultdict(list)
        for row in rows:
            strata[row["family"], row["difficulty"]].append(row)
        rows = []
        for (family, difficulty), stratum in sorted(strata.items()):
            if args.balanced_hard:
                quota = {1: 300, 2: 500, 3: 700}[difficulty]
            else:
                quota = args.hard_quota if family in weak_families and difficulty >= 2 else args.rehearsal_quota
            rows.extend(rng.sample(stratum, min(quota, len(stratum))))
    for row in rows:
        if row["family"] == "coding":
            row["solution"] = annotate(row["solution"])
    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} train-only examples to {args.out}")


if __name__ == "__main__":
    main()
