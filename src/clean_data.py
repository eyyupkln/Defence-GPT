"""Clean the collected records: repair what can be repaired and drop what cannot.

Input:  data/raw/collected.jsonl          {id, log, target}; the cleaning step never sees
                                          the ground truth of the noise step
Output: data/processed/clean.jsonl        clean records with their fields read from the log
        data/processed/cleaning_log.jsonl the decision for every collected record
        results/cleaning_summary.md       counts and one before/after example per step

Steps, in order. A record goes through all of them unless one drops it:
  1. empty       drop records with an empty log or target
  2. encoding    repair mojibake and decomposed letters; drop text with lost bytes
  3. whitespace  collapse runs of spaces and tabs
  4. log_format  read the log and write it in canonical form (letter case, units);
                 drop lines that cannot be read (cut or garbled)
  5. values      every value must lie in its normal range or in an event range, and the
                 tag must agree with the values; drop the record otherwise
  6. label       the target must be made of the approved sentences (events.py) of these
                 events with these numbers; repair its letter case and Turkish letters,
                 drop wrong labels
  7. duplicate   of the lines with the same content (ignoring address and time stamp),
                 keep the most complete one and drop the others

Run from the repository root:
    python -m src.clean_data
"""

import argparse
import re
import string
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

from src.data_io import read_jsonl, visible, write_jsonl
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
SYS_OK = EVENTS_BY_CODE["SYS_OK"]


# ---------------- Approved sentences ----------------
def template_pattern(template: str) -> str:
    """A regex for the folded form of a template; each {FIELD} becomes a named number group."""
    pattern = ""
    for literal, field_name, _, _ in string.Formatter().parse(template):
        pattern += re.escape(fold(literal))
        if field_name:
            pattern += rf"(?P<{field_name}>-?\d+(?:\.\d+)?)"
    return pattern


TEMPLATE_PATTERNS = {event.code: [template_pattern(t) for t in event.templates] for event in EVENTS}
_ALL_PATTERNS = [pattern for patterns in TEMPLATE_PATTERNS.values() for pattern in patterns]
if len(set(_ALL_PATTERNS)) != len(_ALL_PATTERNS):
    raise RuntimeError("two templates look the same after folding, so a match would be ambiguous")


@lru_cache(maxsize=None)
def combined_pattern(key: tuple[tuple[str, int], ...]) -> re.Pattern:
    """Regex for a whole target: one template per event, joined by single spaces."""
    return re.compile(" ".join(TEMPLATE_PATTERNS[code][template_id] for code, template_id in key))


def match_target(target: str, orders: list[list[Event]], values: dict[str, str]) -> tuple[list[Event], list[int]] | None:
    """Find the approved sentences the target is made of, with exactly the log's numbers.

    orders: the possible sentence orders of the events.
    Returns (events in sentence order, template ids), or None if the target does not
    say what the log says (another event, another number, or not an approved sentence).
    """
    folded = fold(target)
    for events in orders:
        for template_ids in product(*(range(len(event.templates)) for event in events)):
            key = tuple((event.code, template_id) for event, template_id in zip(events, template_ids))
            match = combined_pattern(key).fullmatch(folded)
            if match and all(number == values[name] for name, number in match.groupdict().items()):
                return events, list(template_ids)
    return None


def render_target(events: list[Event], template_ids: list[int], values: dict[str, str]) -> str:
    """Write the approved sentences with the log's numbers (the canonical target)."""
    return " ".join(
        event.templates[template_id].format(**{field.name: values[field.name] for field in event.fields})
        for event, template_id in zip(events, template_ids)
    )


def classify(name: str, value: float):
    """Where a value lies: "normal", the abnormal Event whose range holds it, or None (implausible)."""
    normal = NORMAL_BY_NAME[name]
    if normal.low <= value <= normal.high:
        return "normal"
    for event in ABNORMAL_EVENTS:
        if any(field.name == name and field.low <= value <= field.high for field in event.fields):
            return event
    return None


def is_unknown_input(work: dict) -> bool:
    """Free text, or a log line that names only events and sensors this model does not know."""
    return work["parsed"] is None or not work["parsed"].known


# ---------------- Steps ----------------
# Each step gets the record being cleaned (a dict) and may change it. It returns a
# drop reason ("reason: detail") or None if the record goes on to the next step.
def step_empty(work: dict) -> str | None:
    if not work["log"].strip() or not work["target"].strip():
        return "empty log or target"
    return None


def step_encoding(work: dict) -> str | None:
    work["log"], work["target"] = fix_encoding(work["log"]), fix_encoding(work["target"])
    if "�" in work["log"] + work["target"]:  # "�" appears only where bytes were lost
        return "replacement character: bytes were lost"
    return None


def step_whitespace(work: dict) -> str | None:
    work["log"], work["target"] = collapse_whitespace(work["log"]), collapse_whitespace(work["target"])
    return None


def step_log_format(work: dict) -> str | None:
    work["parsed"] = None
    if not looks_like_log(work["log"]):  # free text
        if contains_known_name(work["log"]):
            return "free text that names a sensor (a broken log line)"
        return None
    parsed = parse_log(work["log"])
    if parsed is None:
        return "log cannot be read (cut or garbled)"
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
            return f"implausible value: {name}={value}"
        if state != "normal":
            found.append(state)
    if not found:
        if not all(field.name in parsed.fields for field in SYS_OK.fields):
            return "no abnormal value, but not a full status report either"
        found = [SYS_OK]
    if len(found) > 2:
        return f"more than two abnormal values: {len(found)}"
    if parsed.codes:
        if sorted(parsed.codes) != sorted(event.code for event in found):
            return f"tag does not match the values: {'|'.join(parsed.codes)}"
        work["orders"] = [[EVENTS_BY_CODE[code] for code in parsed.codes]]  # the tag gives the order
    else:
        found.sort(key=lambda event: SEVERITY_RANK[event.severity])
        same_severity = len(found) == 2 and found[0].severity == found[1].severity
        work["orders"] = [found, found[::-1]] if same_severity else [found]
    return None


def step_label(work: dict) -> str | None:
    if is_unknown_input(work):
        if fold(work["target"]) != fold(UNKNOWN_TARGET):
            return "target is not the unknown-input sentence"
        work["target"] = UNKNOWN_TARGET
        return None
    values = work["parsed"].fields
    match = match_target(work["target"], work["orders"], values)
    if match is None:
        return "target does not match the events and values of the log"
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
STEP_NAMES = [name for name, _ in STEPS] + ["duplicate"]


def clean_record(raw: dict) -> tuple[dict, dict, list[str]]:
    """Run the steps on one collected record.

    Returns (the record being cleaned, its decision, the steps that changed it).
    """
    work = {"id": raw["id"], "log": raw["log"], "target": raw["target"]}
    fixed_by = []
    for name, step in STEPS:
        before = (work["log"], work["target"])
        reason = step(work)
        if reason:
            return work, {"id": raw["id"], "action": "drop", "step": name, "reason": reason, "fixed_by": fixed_by}, fixed_by
        if (work["log"], work["target"]) != before:
            fixed_by.append(name)
    action = "fix" if fixed_by else "keep"
    return work, {"id": raw["id"], "action": action, "step": None, "reason": None, "fixed_by": fixed_by}, fixed_by


def output_record(work: dict) -> dict:
    """The clean record, with its fields read from the cleaned log (same layout as the generator's)."""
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


def clean_dataset(collected: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """Clean all records. Returns (clean records, decisions, before/after examples per step)."""
    candidates, decisions, examples = [], [], {}
    for raw in collected:
        work, decision, fixed_by = clean_record(raw)
        decisions.append(decision)
        if decision["action"] == "drop":
            examples.setdefault(("drop", decision["step"]), (raw, None, decision["reason"]))
            continue
        record = output_record(work)
        # The content of the line: the line without its address and time stamp.
        content = write_log(work["parsed"], with_meta=False) if work["parsed"] else work["log"]
        candidates.append((record, content))
        if len(fixed_by) == 1:  # an example where only this step changed something
            examples.setdefault(("fix", fixed_by[0]), (raw, record, None))

    # 7. duplicate: of all lines with the same content keep the most complete one (the
    # longest: a cut line is shorter than the full one); on a tie keep the first one.
    best = {}
    for record, content in candidates:
        if content not in best or len(record["log"]) > len(best[content]["log"]):
            best[content] = record
    decision_by_id = {decision["id"]: decision for decision in decisions}
    kept = []
    for record, content in candidates:
        chosen = best[content]
        if chosen is record:
            kept.append(record)
            continue
        if record["log"] == chosen["log"]:
            same = "same line"
        elif len(chosen["log"]) > len(record["log"]):
            same = "same content as a more complete line"
        else:
            same = "same content with another address or time stamp"
        decision = decision_by_id[record["id"]]
        decision.update(action="drop", step="duplicate", reason=f"{same}: record {chosen['id']}")
        examples.setdefault(("drop", "duplicate"), ({"log": record["log"]}, chosen, decision["reason"]))
    return kept, decisions, examples


# ---------------- Summary ----------------
def summary_markdown(collected: list[dict], kept: list[dict], decisions: list[dict], examples: dict) -> str:
    """Counts per step, drop reasons and one before/after example per step, as Markdown."""
    actions = Counter(decision["action"] for decision in decisions)
    fixed = Counter(step for decision in decisions if decision["action"] != "drop" for step in decision["fixed_by"])
    dropped = Counter(decision["step"] for decision in decisions if decision["action"] == "drop")
    reasons = Counter(decision["reason"].split(":")[0] for decision in decisions if decision["action"] == "drop")
    lines = [
        "# Cleaning summary",
        "",
        "Generated by `python -m src.clean_data` from `data/raw/collected.jsonl`.",
        "",
        f"- Collected records: {len(collected):,}",
        f"- Kept: {len(kept):,} ({actions['keep']:,} unchanged, {actions['fix']:,} repaired)",
        f"- Dropped: {actions['drop']:,}",
        "",
        "| Step | Records repaired | Records dropped |",
        "|---|---:|---:|",
        *[f"| {step} | {fixed[step]:,} | {dropped[step]:,} |" for step in STEP_NAMES],
        "",
        "A repaired record can be changed by more than one step.",
        "",
        "## Drop reasons",
        "",
        "| Reason | Records |",
        "|---|---:|",
        *[f"| {reason} | {count:,} |" for reason, count in reasons.most_common()],
        "",
        "## One example per step",
    ]
    for step in STEP_NAMES:
        for kind in ("fix", "drop"):
            if (kind, step) not in examples:
                continue
            raw, record, reason = examples[(kind, step)]
            lines += ["", f"### {step}: {'repaired' if kind == 'fix' else 'dropped'}", ""]
            if kind == "fix":
                field = "target" if raw["target"] != record["target"] and raw["log"] == record["log"] else "log"
                lines += [f"- before ({field}): `{visible(raw[field])}`", f"- after ({field}): `{visible(record[field])}`"]
            elif step == "duplicate":
                lines += [f"- kept: `{visible(record['log'])}`", f"- dropped: `{visible(raw['log'])}`",
                          f"- reason: {reason}"]
            else:
                lines += [f"- log: `{visible(raw['log'])}`", f"- target: `{visible(raw['target'])}`",
                          f"- reason: {reason}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the collected records.")
    parser.add_argument("--inp", type=Path, default=Path("data/raw/collected.jsonl"), help="collected records")
    parser.add_argument("--out", type=Path, default=Path("data/processed/clean.jsonl"), help="clean records")
    parser.add_argument("--log", type=Path, default=Path("data/processed/cleaning_log.jsonl"), help="decisions")
    parser.add_argument("--summary", type=Path, default=Path("results/cleaning_summary.md"), help="summary")
    args = parser.parse_args()

    collected = read_jsonl(args.inp)
    kept, decisions, examples = clean_dataset(collected)
    write_jsonl(kept, args.out)
    write_jsonl(decisions, args.log)
    summary = summary_markdown(collected, kept, decisions, examples)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(summary, encoding="utf-8", newline="\n")
    print(summary)


if __name__ == "__main__":
    main()
