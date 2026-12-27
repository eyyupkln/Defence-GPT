"""Write the trained model for the web page: docs/model/weights.bin and docs/model/model.json.

Run: python -m src.export_web
"""

import argparse
import json
from pathlib import Path

import torch

from src.checks import LEVELS, TRAINED_NAMES
from src.events import EVENTS, NORMAL_FIELDS, UNKNOWN_TARGET
from src.normalize import UNIT_BY_SPELLING


def names_and_sentences() -> dict:
    """What the page needs to read a log line and to check an explanation."""
    return {
        "sensors": {field.name: field.unit for field in NORMAL_FIELDS},
        "units": dict(sorted(UNIT_BY_SPELLING.items())),
        "trained_names": sorted(TRAINED_NAMES),
        "events": [{"code": event.code, "level": LEVELS[event.severity],
                    "templates": [*event.templates, *event.no_value_templates]} for event in EVENTS],
        "unknown": UNKNOWN_TARGET,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("docs/model"))
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint_dir / "model.pt", map_location="cpu", weights_only=True)
    tokenizer = json.loads((args.checkpoint_dir / "tokenizer.json").read_text(encoding="utf-8"))
    weights = torch.cat([tensor.flatten() for tensor in checkpoint["model"].values()]).numpy().astype("<f4")
    page = {"config": checkpoint["config"], "parameters": len(weights), **tokenizer, **names_and_sentences()}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "weights.bin").write_bytes(weights.tobytes())
    (args.out / "model.json").write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"{len(weights):,} parameters written to {args.out}")


if __name__ == "__main__":
    main()
