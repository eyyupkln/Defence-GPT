"""Clean the collected records: repair what can be repaired, drop the rest.

Only reads data/raw/collected.jsonl (never the noise ground truth).
Steps: empty, encoding, whitespace, log_format, values, label, duplicate.

Run: python -m src.clean_data
"""

import argparse
import re
import string
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

from src.data_io import read_jsonl, write_json, write_jsonl
from src.events import (
    EVENTS,
    EVENTS_BY_CODE,
    INFO,
    NORMAL_BY_NAME,
    SEVERITY_RANK,
    UNKNOWN_CODE,
    UNKNOWN_SEVERITY,
    UNKNOWN_TARGET,
    Event,
)
from src.normalize import (
    collapse_whitespace,
    contains_known_name,
    fix_encoding,
    fold,
    looks_like_log,
    parse_log,
    write_log,
)

ABNORMAL_EVENTS = [event for event in EVENTS if event.severity != INFO]
SYS_OK, VALUES_OK = EVENTS_BY_CODE["SYS_OK"], EVENTS_BY_CODE["VALUES_OK"]


def template_pattern(template: str) -> str:
    """Regex for a folded template; each {FIELD} becomes a number group."""
    pattern = ""
    for literal, field_name, _, _ in string.Formatter().parse(template):
        pattern += re.escape(fold(literal))
        if field_name:
            pattern += rf"(?P<{field_name}>-?\d+(?:\.\d+)?)"
    return pattern


_ALL_PATTERNS = [template_pattern(t) for event in EVENTS for t in event.templates + event.no_value_templates]
if len(set(_ALL_PATTERNS)) != len(_ALL_PATTERNS):
    raise RuntimeError("two templates are equal after folding")


@lru_cache(maxsize=None)
def combined_pattern(templates: tuple[str, ...]) -> re.Pattern:
    return re.compile(" ".join(template_pattern(template) for template in templates))


def match_target(target: str, orders: list[list[Event]], values: dict[str, str]):
    """Return (events, template ids) if the target is made of the approved sentences
    of these events with exactly the log's numbers, otherwise None. An event whose
    value is not in the log must use a sentence without numbers."""
    folded = fold(target)
    for events in orders:
        options = [event.templates_for(values) for event in events]
        for template_ids in product(*(range(len(templates)) for templates in options)):
            chosen = tuple(templates[i] for templates, i in zip(options, template_ids))
            match = combined_pattern(chosen).fullmatch(folded)
            if match and all(number == values[name] for name, number in match.groupdict().items()):
                return events, list(template_ids)
    return None


def render_target(events: list[Event], template_ids: list[int], values: dict[str, str]) -> str:
    return " ".join(
        event.templates_for(values)[template_id].format(**values)
        for event, template_id in zip(events, template_ids)
    )


def classify(name: str, value: float):
    """Return "normal", the abnormal event whose range holds the value, or None."""
    normal = NORMAL_BY_NAME[name]
    if normal.low <= value <= normal.high:
        return "normal"
    for event in ABNORMAL_EVENTS:
        if any(field.name == name and field.low <= value <= field.high for field in event.fields):
            return event
    return None


def is_unknown_input(work: dict) -> bool:
    return work["parsed"] is None or not work["parsed"].known


# Each step may change `work` and returns a drop reason, or None to go on.
def step_empty(work: dict) -> str | None:
    if not work["log"].strip() or not work["target"].strip():
        return "empty log or target"
    return None


def step_encoding(work: dict) -> str | None:
    work["log"], work["target"] = fix_encoding(work["log"]), fix_encoding(work["target"])
    if "�" in work["log"] + work["target"]:  # bytes were lost
        return "replacement character"
    return None


def step_whitespace(work: dict) -> str | None:
    work["log"], work["target"] = collapse_whitespace(work["log"]), collapse_whitespace(work["target"])
    return None


def step_log_format(work: dict) -> str | None:
    work["parsed"] = None
    if not looks_like_log(work["log"]):
        if contains_known_name(work["log"]):
            return "free text that names a sensor"
        return None
    parsed = parse_log(work["log"])
    if parsed is None:
        return "log cannot be read"
    work["parsed"], work["log"] = parsed, write_log(parsed)
    return None


def step_values(work: dict) -> str | None:
    if is_unknown_input(work):
        return None
    parsed = work["parsed"]
    found = []
    for name, value in parsed.fields.items():
        state = classify(name, float(value))
        if state is None:
            return "implausible value"
        if state != "normal":
            found.append(state)
    # a tagged fault whose value is not in the line, e.g. "[GPS_LOST] | TS:14:45:22"
    for code in parsed.codes:
        event = EVENTS_BY_CODE[code]
        if event.severity != INFO and not event.has_values(parsed.fields):
            found.append(event)
    if not found:
        found = [SYS_OK if SYS_OK.has_values(parsed.fields) else VALUES_OK]
    if len(found) > 2:
        return "more than two events"
    if parsed.codes:
        event_of = {event.log_code or event.code: event for event in found}
        if sorted(parsed.codes) != sorted(event_of):
            return "tag does not match the values"
        work["orders"] = [[event_of[code] for code in parsed.codes]]
    else:
        found.sort(key=lambda event: SEVERITY_RANK[event.severity])
        same_severity = len(found) == 2 and found[0].severity == found[1].severity
        work["orders"] = [found, found[::-1]] if same_severity else [found]
    return None


def step_label(work: dict) -> str | None:
    if is_unknown_input(work):
        if fold(work["target"]) != fold(UNKNOWN_TARGET):
            return "wrong target for unknown input"
        work["target"] = UNKNOWN_TARGET
        return None
    values = work["parsed"].fields
    match = match_target(work["target"], work["orders"], values)
    if match is None:
        return "target does not match the log"
    work["events"], work["template_ids"] = match
    work["target"] = render_target(work["events"], work["template_ids"], values)
    return None


STEPS = [
    ("empty", step_empty),
    ("encoding", step_encoding),
    ("whitespace", step_whitespace),
    ("log_format", step_log_format),
    ("values", step_values),
    ("label", step_label),
]


def clean_record(raw: dict) -> tuple[dict, dict]:
    work = {"id": raw["id"], "log": raw["log"], "target": raw["target"]}
    decision = {"id": raw["id"], "action": "keep", "step": None, "reason": None, "fixed_by": []}
    for name, step in STEPS:
        before = (work["log"], work["target"])
        reason = step(work)
        if reason:
            decision.update(action="drop", step=name, reason=reason)
            return work, decision
        if (work["log"], work["target"]) != before:
            decision["fixed_by"].append(name)
    if decision["fixed_by"]:
        decision["action"] = "fix"
    return work, decision


def output_record(work: dict) -> dict:
    parsed = work["parsed"]
    record = {"id": work["id"], "log": work["log"], "target": work["target"]}
    if is_unknown_input(work):
        return record | {"events": [UNKNOWN_CODE], "values": {}, "context": {}, "template_ids": [],
                         "severity": UNKNOWN_SEVERITY, "syntax": parsed.syntax if parsed else "text",
                         "tagged": bool(parsed and parsed.codes)}
    event_fields = {field.name for event in work["events"] for field in event.fields}
    return record | {
        "events": [event.code for event in work["events"]],
        "values": {name: value for name, value in parsed.fields.items() if name in event_fields},
        "context": {name: value for name, value in parsed.fields.items() if name not in event_fields},
        "template_ids": work["template_ids"],
        "severity": work["events"][0].severity,
        "syntax": parsed.syntax,
        "tagged": bool(parsed.codes),
    }


def clean_dataset(collected: list[dict]) -> tuple[list[dict], list[dict]]:
    candidates, decisions = [], []
    for raw in collected:
        work, decision = clean_record(raw)
        decisions.append(decision)
        if decision["action"] != "drop":
            # content = the line without address and time stamp
            content = write_log(work["parsed"], with_meta=False) if work["parsed"] else work["log"]
            candidates.append((output_record(work), content))

    # duplicate step: keep the longest line of each content (a cut line is shorter)
    best = {}
    for record, content in candidates:
        if content not in best or len(record["log"]) > len(best[content]["log"]):
            best[content] = record
    decision_by_id = {decision["id"]: decision for decision in decisions}
    kept = []
    for record, content in candidates:
        if best[content] is record:
            kept.append(record)
        else:
            decision_by_id[record["id"]].update(action="drop", step="duplicate", reason="duplicate")
    return kept, decisions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", type=Path, default=Path("data/raw/collected.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/clean.jsonl"))
    parser.add_argument("--log", type=Path, default=Path("data/processed/cleaning_log.jsonl"))
    parser.add_argument("--stats", type=Path, default=Path("results/cleaning_stats.json"))
    args = parser.parse_args()

    collected = read_jsonl(args.inp)
    kept, decisions = clean_dataset(collected)
    write_jsonl(kept, args.out)
    write_jsonl(decisions, args.log)

    dropped = [d for d in decisions if d["action"] == "drop"]
    stats = {
        "collected": len(collected),
        "kept": len(kept),
        "repaired": sum(d["action"] == "fix" for d in decisions),
        "dropped": len(dropped),
        "repaired_by_step": Counter(s for d in decisions if d["action"] == "fix" for s in d["fixed_by"]),
        "dropped_by_step": Counter(d["step"] for d in dropped),
        "drop_reasons": Counter(d["reason"] for d in dropped),
    }
    write_json(stats, args.stats)
    print(f"collected {stats['collected']}, kept {stats['kept']} "
          f"({stats['repaired']} repaired), dropped {stats['dropped']}")
    for step, count in stats["dropped_by_step"].most_common():
        print(f"  dropped by {step}: {count}")


if __name__ == "__main__":
    main()
