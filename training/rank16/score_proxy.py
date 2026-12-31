"""Local proxy metrics. Use the organiser's scorer for official development data."""
import argparse
from collections import defaultdict
import csv
import re
from pathlib import Path

from common import dump_json, read_jsonl


def normalize(answer):
    text = str(answer).casefold().strip().strip("`*'\"").strip().rstrip(".!?").strip()
    text = re.sub(r"^(?:the|an|a) +", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return re.sub(r"\s+", " ", text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    buckets = defaultdict(lambda: defaultdict(list))
    groups = defaultdict(list)
    errors = []
    expected = {str(row["id"]): row for row in read_jsonl(args.labels)}
    observed = {}
    with args.predictions.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["id"]
            if key in observed or key not in expected:
                raise ValueError(f"Unexpected or duplicate identifier {key}")
            observed[key] = row["answer"]
    if not expected or not observed:
        raise ValueError("The labels and predictions must each contain at least one row")
    for key, row in expected.items():
        answer = observed.get(key, "")
        hit = bool(answer) and normalize(answer) == normalize(row["answer"])
        buckets[row["split"]][row["family"]].append(hit)
        if row["split"] == "paired":
            groups[row["group"]].append((hit, normalize(answer)))
        if not hit:
            errors.append({"id": key, "expected": row["answer"], "predicted": answer})
    by_split = {
        split: sum(sum(hits) / len(hits) for hits in families.values()) / len(families)
        for split, families in buckets.items()
    }
    report = {
        "split_macro_accuracy": by_split,
        "family_accuracy": {
            split: {family: {"correct": sum(hits), "count": len(hits)} for family, hits in families.items()}
            for split, families in buckets.items()
        },
        "observed_predictions": len(observed),
        "expected_predictions": len(expected),
        "nonempty_predictions": sum(bool(answer) for answer in observed.values()),
        "errors": errors,
    }
    if {"seen", "harder", "unseen"} <= by_split.keys():
        report["proxy_objective"] = by_split["seen"] ** .3 * by_split["harder"] ** .3 * by_split["unseen"] ** .4
    if groups:
        pairs = [pair for pair in groups.values() if len(pair) == 2]
        report["paired"] = {
            "count": len(pairs),
            "both_correct": sum(all(hit for hit, _ in pair) for pair in pairs),
            "both_nonempty_and_changed": sum(bool(pair[0][1] and pair[1][1]) and pair[0][1] != pair[1][1] for pair in pairs),
        }
    dump_json(args.out, report)
    print(by_split, flush=True)


if __name__ == "__main__":
    main()
