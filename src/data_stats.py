"""Statistics of the prepared dataset (size, class balance, text lengths),
two plots and a 50-record sample of each split.

Run: python -m src.data_stats --seed 42
"""

import argparse
import random
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save images without opening a window
import matplotlib.pyplot as plt  # noqa: E402

from src.data_io import read_jsonl, write_json, write_jsonl  # noqa: E402
from src.events import EVENTS, EVENTS_BY_CODE, UNKNOWN_CODE  # noqa: E402

SPLITS = ("train", "val", "test")
SAMPLE_SIZE = 50
COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}  # colour-blind safe
MUTED, GRID = "#52514e", "#e4e3df"


def describe(values: list[int]) -> dict:
    ordered = sorted(values)
    return {
        "mean": round(statistics.mean(ordered), 1),
        "median": statistics.median(ordered),
        "p95": ordered[int(0.95 * (len(ordered) - 1))],
        "max": ordered[-1],
    }


def without_value(record: dict) -> bool:
    """The log names an event but does not give its value."""
    return any(code in EVENTS_BY_CODE and not EVENTS_BY_CODE[code].has_values(record["values"])
               for code in record["events"])


def style(ax, grid_axis: str) -> None:
    ax.grid(axis=grid_axis, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)


def plot_class_balance(splits: dict, path: Path) -> None:
    codes = [event.code for event in EVENTS] + [UNKNOWN_CODE]
    fig, ax = plt.subplots(figsize=(8, 9))
    height = 0.27
    for i, name in enumerate(SPLITS):
        counts = Counter(code for record in splits[name] for code in record["events"])
        shares = [100 * counts[code] / len(splits[name]) for code in codes]
        ax.barh([row + (i - 1) * height for row in range(len(codes))], shares,
                height=height, color=COLORS[name], label=name)
    ax.set_yticks(range(len(codes)), codes)
    ax.invert_yaxis()
    ax.set_xlabel("records in the split (%)")
    ax.set_title("Share of records per event in each split", loc="left", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False)
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_text_lengths(records: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, field, title in zip(axes, ("log", "target"), ("Log lines", "Turkish explanations (targets)")):
        ax.hist([len(record[field]) for record in records], bins=40, color=COLORS["train"])
        ax.set_title(title, loc="left")
        ax.set_xlabel("length (characters)")
        ax.set_ylabel("records")
        style(ax, "y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = {name: read_jsonl(args.processed_dir / f"{name}.jsonl") for name in SPLITS}
    prepared = [record for name in SPLITS for record in splits[name]]

    stats = {
        "size": {
            "generated": len(read_jsonl(args.raw_dir / "generated.jsonl")),
            "collected": len(read_jsonl(args.raw_dir / "collected.jsonl")),
            "prepared": len(prepared),
            **{name: len(records) for name, records in splits.items()},
        },
        # a record with two events is counted under both
        "records_per_event": Counter(code for record in prepared for code in record["events"]),
        "severity_per_split": {name: Counter(r["severity"] for r in splits[name]) for name in SPLITS},
        "syntax_per_split": {name: Counter(r["syntax"] for r in splits[name]) for name in SPLITS},
        "two_event_records_per_split": {name: sum(len(r["events"]) == 2 for r in splits[name]) for name in SPLITS},
        "untagged_per_split": {name: sum(not r["tagged"] for r in splits[name]) for name in SPLITS},
        "without_value_per_split": {name: sum(without_value(r) for r in splits[name]) for name in SPLITS},
        "length_characters": {
            "log": describe([len(r["log"]) for r in prepared]),
            "target": describe([len(r["target"]) for r in prepared]),
        },
        "length_words": {
            "log": describe([len(r["log"].split()) for r in prepared]),
            "target": describe([len(r["target"].split()) for r in prepared]),
        },
    }
    write_json(stats, args.results_dir / "data_stats.json")

    plots = args.results_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    plot_class_balance(splits, plots / "class_balance.png")
    plot_text_lengths(prepared, plots / "text_lengths.png")

    rng = random.Random(f"data_stats-{args.seed}")
    for name, records in splits.items():
        write_jsonl(rng.sample(records, SAMPLE_SIZE), args.sample_dir / f"{name}.jsonl")

    print("size:", stats["size"])
    print("records per event:", dict(stats["records_per_event"]))
    print("length in characters:", stats["length_characters"])


if __name__ == "__main__":
    main()
