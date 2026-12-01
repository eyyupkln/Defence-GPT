"""Compare the cleaning decisions with the ground truth of the noise step.

A record with "drop" noise must be dropped. Any other record must be kept and,
after cleaning, be equal to its original clean record.

Run: python -m src.measure_cleaning
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from src.add_noise import expected_action
from src.data_io import read_jsonl, write_json

CHECKED_FIELDS = ("log", "target", "events", "values", "context", "template_ids", "severity", "syntax", "tagged")


def is_correct(expected: str, decision: dict, cleaned: dict | None, original: dict) -> bool:
    if expected == "drop":
        return decision["action"] == "drop"
    return decision["action"] != "drop" and all(cleaned[f] == original[f] for f in CHECKED_FIELDS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", type=Path, default=Path("data/raw/generated.jsonl"))
    parser.add_argument("--truth", type=Path, default=Path("data/raw/noise_truth.jsonl"))
    parser.add_argument("--clean", type=Path, default=Path("data/processed/clean.jsonl"))
    parser.add_argument("--decisions", type=Path, default=Path("data/processed/cleaning_log.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/cleaning_quality.json"))
    args = parser.parse_args()

    original = {r["id"]: r for r in read_jsonl(args.generated)}
    cleaned = {r["id"]: r for r in read_jsonl(args.clean)}
    decision = {d["id"]: d for d in read_jsonl(args.decisions)}
    truth = read_jsonl(args.truth)

    confusion = Counter()
    per_noise = defaultdict(lambda: {"records": 0, "correct": 0})
    correct_total = wrong_label = 0
    for item in truth:
        d, orig = decision[item["id"]], original[item["source_id"]]
        expected = expected_action(item["noise"])
        confusion[f"{expected} -> {d['action']}"] += 1
        correct = is_correct(expected, d, cleaned.get(item["id"]), orig)
        correct_total += correct
        for flag in item["noise"] or ["no noise"]:
            per_noise[flag]["records"] += 1
            per_noise[flag]["correct"] += correct
        # a kept record whose label differs from the original would be a wrong training example
        if d["action"] != "drop" and any(cleaned[item["id"]][f] != orig[f] for f in ("target", "events", "values")):
            wrong_label += 1

    true_drops = sum(n for key, n in confusion.items() if key == "drop -> drop")
    all_drops = sum(n for key, n in confusion.items() if key.endswith("-> drop"))
    expected_drops = sum(n for key, n in confusion.items() if key.startswith("drop ->"))
    result = {
        "records": len(truth),
        "handled_correctly": round(correct_total / len(truth), 4),
        "drop_precision": round(true_drops / all_drops, 4),
        "drop_recall": round(true_drops / expected_drops, 4),
        "kept_with_wrong_label": wrong_label,
        "expected_vs_actual": confusion,
        "per_noise": per_noise,
    }
    write_json(result, args.out)
    for key in ("handled_correctly", "drop_precision", "drop_recall", "kept_with_wrong_label"):
        print(f"{key}: {result[key]}")


if __name__ == "__main__":
    main()
