"""Test logs rewritten in eight formats that the training never shows.

Neither the generator nor augment.py writes these layouts, so the score shows how
well the model reads a layout it has not seen. Some share words with augment.py
("battery voltage"): they test new layouts, not new words. They were used while the
model was developed, so they are a development set; the final proof is the real
external test.

Run: python -m src.unseen_formats
"""

import argparse
import random
from pathlib import Path

import torch

from src import baseline
from src.augment import FIELD_NAMES
from src.data_io import read_jsonl, write_json
from src.dataset import encode_prompt
from src.evaluate import load_model, references, score, translate_all
from src.events import EVENTS_BY_CODE, NORMAL_BY_NAME, UNKNOWN_CODE, UNKNOWN_TARGET
from src.normalize import normalize_log, parse_log

LONG_NAMES = {
    "BAT_VOLT": "battery_voltage", "CURR": "current", "TEMP_CPU": "cpu_temperature",
    "TEMP_MOT": "motor_temperature", "GPS_SAT": "satellites", "HDOP": "gps_hdop",
    "EKF_VAR": "ekf_variance", "MAG_DIFF": "compass_difference", "ALT": "altitude",
    "SPEED": "airspeed", "RPM": "motor_rpm", "VIBE": "vibration", "RSSI": "signal_strength",
    "PKT_LOSS": "packet_loss", "WIND": "wind_speed",
}
# the long names must be new: none of them is a name the training uses
if {name.lower() for name in LONG_NAMES.values()} & {name.lower() for names in FIELD_NAMES.values() for name in names}:
    raise RuntimeError("a long name is also a training name")


# Each format gets the event codes, the fields as (name, value, unit) and a time stamp.
def csv(codes, fields, ts):
    """14:45:22,BAT_CRIT,BAT_VOLT,9.2,ALT,120"""
    return ",".join([ts, *codes, *(text for name, value, _ in fields for text in (name, value))])


def spaces(codes, fields, ts):
    """14:45:22 BAT_CRIT BAT_VOLT 9.2 V ALT 120 m"""
    return " ".join([ts, *codes, *(f"{name} {value} {unit}".strip() for name, value, unit in fields)])


def logfmt(codes, fields, ts):
    """time=14:45:22 level=info event=BAT_CRIT BAT_VOLT=9.2V ALT=120m"""
    return " ".join([f"time={ts}", "level=info", *(f"event={code}" for code in codes),
                     *(f"{name}={value}{unit}" for name, value, unit in fields)])


def xml(codes, fields, ts):
    """<log event="BAT_CRIT" BAT_VOLT="9.2" ALT="120"/>"""
    attributes = [f'event="{code}"' for code in codes] + [f'{name}="{value}"' for name, value, _ in fields]
    return "<log " + " ".join(attributes) + "/>"


def arrow(codes, fields, ts):
    """<BAT_CRIT> BAT_VOLT -> 9.2V / ALT -> 120m"""
    values = " / ".join(f"{name} -> {value}{unit}" for name, value, unit in fields)
    return " ".join([*(f"<{code}>" for code in codes), values])


def syslog(codes, fields, ts):
    """Dec 04 14:45:22 uav0 BAT_CRIT: BAT_VOLT is 9.2 V, ALT is 120 m"""
    head = "".join(f"{code}: " for code in codes) or "telemetry: "
    return f"Dec 04 {ts} uav0 " + head + ", ".join(f"{name} is {value} {unit}".strip() for name, value, unit in fields)


def long_names(codes, fields, ts):
    """[BAT_CRIT] battery_voltage=9.2V altitude=120m | TS:14:45:22"""
    tag = f"[{'|'.join(codes)}] " if codes else ""
    return tag + " ".join(f"{LONG_NAMES[name]}={value}{unit}" for name, value, unit in fields) + f" | TS:{ts}"


def sentence(codes, fields, ts):
    """battery voltage is 9.2 V; altitude is 120 m (no event code)"""
    return "; ".join(f"{LONG_NAMES[name].replace('_', ' ')} is {value} {unit}".strip() for name, value, unit in fields)


FORMATS = {"csv": csv, "spaces": spaces, "logfmt": logfmt, "xml": xml, "arrow": arrow,
           "syslog": syslog, "long names": long_names, "sentence": sentence}


def rewrite(record: dict, name: str) -> dict:
    """The record with its log in another format, normalised as the app does it."""
    if name == "original":
        return record
    parsed = parse_log(record["log"])
    fields = [(field, value, NORMAL_BY_NAME[field].unit) for field, value in parsed.fields.items()]
    log = normalize_log(FORMATS[name](parsed.codes, fields, parsed.ts or "14:45:22"))
    # without event codes, two events of the same severity may come in either order
    return {**record, "log": log, "tagged": record["tagged"] and name != "sentence"}


def choose_records(records: list[dict], tokenizer, block_size: int, n: int, seed: int) -> tuple[list[dict], int]:
    """n records with values for all their events whose explanation fits in the
    context window in every format; also returns how many were skipped as too long."""
    candidates = [r for r in records if r["events"] != [UNKNOWN_CODE]
                  and all(EVENTS_BY_CODE[code].has_values(r["values"]) for code in r["events"])]
    random.Random(f"unseen_formats-{seed}").shuffle(candidates)
    chosen, skipped = [], 0
    for record in candidates:
        answer = max(len(tokenizer.encode(ref)) for ref in references(record)) + 1
        if all(len(encode_prompt(tokenizer, rewrite(record, name)["log"])) + answer <= block_size
               for name in ["original", *FORMATS]):
            chosen.append(record)
            if len(chosen) == n:
                break
        else:
            skipped += 1
    return chosen, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("results/unseen_formats.json"))
    parser.add_argument("--n", type=int, default=200, help="test records per format")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(args.checkpoint_dir, device)
    records, skipped = choose_records(read_jsonl(args.data), tokenizer, model.block_size, args.n, args.seed)

    names = ["original", *FORMATS]
    rewritten = {name: [rewrite(record, name) for record in records] for name in names}
    all_logs = [r["log"] for name in names for r in rewritten[name]]
    all_outputs = translate_all(model, tokenizer, all_logs, device)  # one call: batches are larger

    result = {"records": len(records), "skipped_too_long": skipped, "formats": {}}
    print(f"{'format':12s} {'model exact':>12s} {'model event':>12s} {'rules exact':>12s}")
    for k, name in enumerate(names):
        recs, outputs = rewritten[name], all_outputs[k * len(records):(k + 1) * len(records)]
        scores = [score(r, out) for r, out in zip(recs, outputs)]
        model_result = {metric: round(sum(s[metric] for s in scores) / len(scores), 4)
                        for metric in ("exact_match", "event_accuracy", "value_accuracy", "invented_numbers")}
        model_result["unknown_output"] = round(sum(out == UNKNOWN_TARGET for out in outputs) / len(outputs), 4)
        rules = sum(baseline.full_rules(r["log"]) in references(r) for r in recs) / len(recs)
        result["formats"][name] = {"example": recs[0]["log"], "model": model_result,
                                   "full_rules": {"exact_match": round(rules, 4)}}
        print(f"{name:12s} {model_result['exact_match']:12.1%} {model_result['event_accuracy']:12.1%} {rules:12.1%}")

    new = [result["formats"][name] for name in FORMATS]
    result["mean_of_new_formats"] = {
        "model": {metric: round(sum(f["model"][metric] for f in new) / len(new), 4) for metric in new[0]["model"]},
        "full_rules": {"exact_match": round(sum(f["full_rules"]["exact_match"] for f in new) / len(new), 4)},
    }
    mean = result["mean_of_new_formats"]
    print(f"{'mean of new':12s} {mean['model']['exact_match']:12.1%} {mean['model']['event_accuracy']:12.1%} "
          f"{mean['full_rules']['exact_match']:12.1%}")
    write_json(result, args.out)


if __name__ == "__main__":
    main()
