"""Test the final model once on external data (data/external/, rules in its README.md).

  ardupilot    232 message texts from the ArduPilot documentation (CC BY-SA 3.0)
  new_formats  50 lines in ten logging formats that the training never uses

The labels were written before the model saw these lines. Lines labelled EXCLUDED
name a known sensor but not a known event; they are translated but not scored.
Metrics as in evaluate.py; a number of an output counts as invented if the log does
not contain it (checks.py).

Run: python -m src.external_test
"""

import argparse
import csv
from pathlib import Path

import torch

from src import baseline
from src.checks import log_numbers, numbers_not_in_log
from src.data_io import write_json
from src.dataset import encode_prompt
from src.evaluate import load_model, references, score, translate_all
from src.events import EVENTS_BY_CODE, UNKNOWN_CODE, UNKNOWN_TARGET
from src.normalize import normalize_log

SETS = {"ardupilot": Path("data/external/ardupilot_messages.csv"),
        "new_formats": Path("data/external/new_format_logs.csv")}
EXCLUDED = "EXCLUDED"
METRICS = ("exact_match", "event_accuracy", "value_accuracy", "invented_numbers")


def check_label(row: dict, events: list[str], values: dict[str, str]) -> None:
    """Stop on a typing error in a label: unknown event, wrong field, or a value
    that is not in the log or not in the range of its event."""
    if events in ([UNKNOWN_CODE], [EXCLUDED]):
        if values:
            raise ValueError(f"{row['id']}: an unknown or excluded line has no values")
        return
    if not all(code in EVENTS_BY_CODE for code in events):
        raise ValueError(f"{row['id']}: unknown event in {events}")
    fields = {field.name: field for code in events for field in EVENTS_BY_CODE[code].fields}
    for name, value in values.items():
        field = fields.get(name)
        if field is None or value not in log_numbers(row["log"]) or not field.low <= float(value) <= field.high:
            raise ValueError(f"{row['id']}: {name}={value} does not fit the log or the events {events}")


def read_set(name: str, path: Path) -> list[dict]:
    """Records shaped like the test split; the other numbers of a line are its context."""
    records = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            events = row["events"].split("+")
            values = dict(item.split("=") for item in row["values"].split(";")) if row["values"] else {}
            check_label(row, events, values)
            others = sorted(log_numbers(row["log"]) - set(values.values()))
            records.append({"id": row["id"], "set": name, "source": row["source"], "log": row["log"],
                            "events": events, "values": values, "tagged": False,
                            "context": {f"n{i}": number for i, number in enumerate(others)}})
    return records


def group_of(record: dict) -> str:
    if record["events"] == [UNKNOWN_CODE]:
        return "unknown"
    if record["events"] in (["SYS_OK"], ["VALUES_OK"]):
        return "only normal values"
    if len(record["events"]) == 2:
        return "two events"
    return "event with value" if record["values"] else "event without value"


def summarize(scores: list[dict], outputs: list[str]) -> dict:
    result = {"records": len(scores)}
    for metric in METRICS:
        result[metric] = round(sum(s[metric] for s in scores) / len(scores), 4)
    result["unknown_output"] = round(sum(out == UNKNOWN_TARGET for out in outputs) / len(outputs), 4)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("results/external_test.json"))
    parser.add_argument("--outputs", type=Path, default=Path("results/external_outputs.csv"))
    args = parser.parse_args()

    records = [record for name, path in SETS.items() for record in read_set(name, path)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(args.checkpoint_dir, device)
    logs = [normalize_log(record["log"]) for record in records]  # as the app does
    too_long = [r["id"] for r, log in zip(records, logs) if r["events"] != [EXCLUDED] and
                len(encode_prompt(tokenizer, log)) + max(len(tokenizer.encode(ref)) for ref in references(r)) + 1
                > model.block_size]
    outputs = {"model": translate_all(model, tokenizer, logs, device),
               "code_lookup": [baseline.code_lookup(log) for log in logs],
               "full_rules": [baseline.full_rules(log) for log in logs]}

    scored = [i for i, r in enumerate(records) if r["events"] != [EXCLUDED]]
    scores = {name: {i: score(records[i], texts[i]) for i in scored} for name, texts in outputs.items()}
    result = {"records": {name: sum(r["set"] == name for r in records) for name in SETS},
              "excluded": sum(r["events"] == [EXCLUDED] for r in records),
              "too_long": too_long, "sets": {}}
    for name in SETS:
        groups = {}
        for i in scored:
            if records[i]["set"] == name:
                groups.setdefault(group_of(records[i]), []).append(i)
                if name == "new_formats":
                    groups.setdefault(f"format: {records[i]['source']}", []).append(i)
        known = [i for i in scored if records[i]["set"] == name and records[i]["events"] != [UNKNOWN_CODE]]
        result["sets"][name] = {
            system: {"known events": summarize([scores[system][i] for i in known], [texts[i] for i in known]),
                     **{group: summarize([scores[system][i] for i in indices], [texts[i] for i in indices])
                        for group, indices in sorted(groups.items())}}
            for system, texts in outputs.items()}
        for system in outputs:
            known_result = result["sets"][name][system]["known events"]
            unknown_result = result["sets"][name][system].get("unknown", {"exact_match": 0.0})
            print(f"{name:12s} {system:12s} known events: exact {known_result['exact_match']:6.1%}, "
                  f"event {known_result['event_accuracy']:6.1%} ({known_result['records']} lines); "
                  f"unknown lines answered 'unknown': {unknown_result['exact_match']:6.1%}")
    print(f"excluded (translated, not scored): {result['excluded']}; too long: {len(too_long)}")
    write_json(result, args.out)

    with args.outputs.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "set", "log", "events", "values", "output", "exact_match", "event_accuracy",
                         "numbers_not_in_log"])
        for i, record in enumerate(records):
            s = scores["model"].get(i)
            writer.writerow([record["id"], record["set"], record["log"], "+".join(record["events"]),
                             ";".join(f"{k}={v}" for k, v in record["values"].items()), outputs["model"][i],
                             "" if s is None else int(s["exact_match"]),
                             "" if s is None else int(s["event_accuracy"]),
                             " ".join(numbers_not_in_log(record["log"], outputs["model"][i]))])


if __name__ == "__main__":
    main()
