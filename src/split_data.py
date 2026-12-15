"""Split the clean records into train / val / test (80/10/10) without leakage.

Records that explain the same events with the same numbers form a group, and a
group always goes to one split. So no log line and no target is shared between
splits (except the fixed sentences without numbers). Every event combination is
split separately, so all splits have the same mix of events.

Run: python -m src.split_data --seed 42
"""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.data_io import read_jsonl, write_json, write_jsonl
from src.normalize import looks_like_log, parse_log, write_log

SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}


def group_key(record: dict) -> tuple:
    fields = record["values"] or record["context"]  # VALUES_OK explains no number: use all its fields
    if not fields:  # unknown input
        return (tuple(record["events"]), record["log"])
    # values as numbers: "9.2" and "9.20" are the same
    values = tuple(sorted((name, float(value)) for name, value in fields.items()))
    return (tuple(sorted(record["events"])), values)


def split_records(records: list[dict], seed: int) -> dict[str, list[dict]]:
    rng = random.Random(f"split_data-{seed}")
    groups = defaultdict(set)  # event combination -> group keys
    for record in records:
        groups[tuple(sorted(record["events"]))].add(group_key(record))

    split_of = {}
    for combination in sorted(groups):
        keys = sorted(groups[combination], key=repr)  # sets have no fixed order
        rng.shuffle(keys)
        n_test = n_val = 0
        if len(keys) >= 3:
            n_test = max(1, round(len(keys) * SHARES["test"]))
            n_val = max(1, round(len(keys) * SHARES["val"]))
        for i, key in enumerate(keys):
            split_of[key] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    splits = {name: [] for name in SHARES}
    for record in records:
        splits[split_of[group_key(record)]].append(record)
    return splits


def content(log: str) -> str:
    """The log line without address and time stamp."""
    parsed = parse_log(log) if looks_like_log(log) else None
    return write_log(parsed, with_meta=False) if parsed else log


def leakage(splits: dict) -> dict:
    """Number of log lines and targets shared by each pair of splits (should be 0)."""
    logs = {name: {content(r["log"]) for r in records} for name, records in splits.items()}
    targets = {name: {r["target"] for r in records if r["values"]} for name, records in splits.items()}
    return {
        f"{a}-{b}": {"shared_logs": len(logs[a] & logs[b]), "shared_targets": len(targets[a] & targets[b])}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", type=Path, default=Path("data/processed/clean.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--stats", type=Path, default=Path("results/split_stats.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = split_records(read_jsonl(args.inp), args.seed)
    for name, records in splits.items():
        write_jsonl(records, args.out_dir / f"{name}.jsonl")

    stats = {
        "records": {name: len(records) for name, records in splits.items()},
        "leakage": leakage(splits),
        "records_per_event": {name: Counter(c for r in records for c in r["events"])
                              for name, records in splits.items()},
    }
    write_json(stats, args.stats)
    print("records:", stats["records"])
    print("leakage:", stats["leakage"])


if __name__ == "__main__":
    main()
