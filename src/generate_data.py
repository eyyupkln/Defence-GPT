"""Generate the clean synthetic dataset: raw log lines with their Turkish explanations.
Noise is added later by add_noise.py.

Run: python -m src.generate_data --n 60000 --seed 42
"""

import argparse
import random
import string
from collections import Counter
from pathlib import Path

from src.data_io import write_jsonl
from src.events import (
    EVENTS,
    EVENTS_BY_CODE,
    INFO,
    NORMAL_FIELDS,
    SEVERITY_RANK,
    UNKNOWN_CODE,
    UNKNOWN_SEVERITY,
    UNKNOWN_TARGET,
    Event,
    Field,
    validate_events,
)

# single: one abnormal event, compound: two, normal: full SYS_OK line,
# partial: only some normal values, unknown: no known event
KIND_WEIGHTS = {"single": 0.52, "compound": 0.20, "normal": 0.13, "partial": 0.12, "unknown": 0.03}
SYNTAX_WEIGHTS = {"bracket": 0.50, "kv": 0.25, "json": 0.25}
UNTAGGED_RATE = 0.40          # no event code: the event must be inferred from the values
PARTIAL_UNTAGGED_RATE = 0.70  # healthy values are usually written without a code
NO_VALUE_RATE = 0.20          # a tagged fault written without its value: "[GPS_LOST] | TS:14:45:22"
CONTEXT_COUNT_WEIGHTS = {0: 0.30, 1: 0.30, 2: 0.25, 3: 0.15}  # extra normal fields per line
PARTIAL_COUNT_WEIGHTS = {1: 0.40, 2: 0.30, 3: 0.20, 4: 0.10}  # fields of a "partial" line

# format variations that stay in the clean data
BARE_RATE = 0.25           # neither address nor time, e.g. values pasted into the app
MISSING_ADDR_RATE = 0.15
MISSING_TS_RATE = 0.15
UNITLESS_RATE = 0.10       # "BAT_VOLT=9.36"
SHORT_NUMBER_RATE = 0.15   # "9.2" instead of "9.20"
LONG_NUMBER_RATE = 0.15    # "9.2047" instead of "9.20"

# systems an electric UAV does not have
UNKNOWN_CODES = ("FUEL_LOW", "HYD_FAIL", "OIL_HOT", "SERVO_ERR", "CAM_FAULT", "GEAR_STUCK", "PAYLOAD_ERR")
UNKNOWN_FIELDS = (
    Field("FUEL_LVL", "%", 0, 100, 0),
    Field("HYD_PRESS", "bar", 50, 250, 0),
    Field("OIL_TEMP", "°C", 40.0, 140.0, 1),
    Field("SERVO_PWM", "us", 900, 2100, 0),
    Field("CAM_TILT", "°", -90, 30, 0),
    Field("PAYLOAD", "kg", 0.0, 5.0, 1),
)
FILLER_WORDS = ("merhaba", "test", "deneme", "hello", "rapor", "durum", "kontrol", "veri")

ABNORMAL_EVENTS = tuple(event for event in EVENTS if event.severity != INFO)
SYS_OK, VALUES_OK = EVENTS_BY_CODE["SYS_OK"], EVENTS_BY_CODE["VALUES_OK"]
KNOWN_NAMES = frozenset([event.code for event in EVENTS] + [field.name for field in NORMAL_FIELDS])


def weighted_choice(weights: dict, rng: random.Random):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def draw_value(field: Field, rng: random.Random) -> str:
    """Value as text. Drawn as whole steps, e.g. 9.9-10.49 -> randint(990, 1049) -> "10.03"."""
    scale = 10 ** field.decimals
    steps = rng.randint(round(field.low * scale), round(field.high * scale))
    return f"{steps / scale:.{field.decimals}f}"


def random_number(field: Field, rng: random.Random) -> str:
    """draw_value, but sometimes with fewer or more digits: "9.20" -> "9.2" or "9.2047"."""
    text = draw_value(field, rng)
    choice = rng.random()
    if choice < SHORT_NUMBER_RATE and "." in text:
        return text.rstrip("0").rstrip(".")
    if choice > 1 - LONG_NUMBER_RATE and field.name != "GPS_SAT":  # a count has no decimals
        digits = "".join(rng.choices(string.digits, k=rng.randint(1, 2)))
        longer = text + digits if "." in text else f"{text}.{digits}"
        if field.low <= float(longer) <= field.high:
            return longer
    return text


def random_time(rng: random.Random) -> str:
    return f"{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}"


def random_meta(rng: random.Random, has_values: bool = True) -> tuple[str | None, str | None]:
    """Random address and time stamp, sometimes left out. A line without values
    keeps its time stamp; alone, "GPS_LOST" could not be told apart from a word."""
    if rng.random() < BARE_RATE:
        return None, (None if has_values else random_time(rng))
    addr = f"0x{rng.randrange(0x1000000):06X}"
    ts = random_time(rng)
    return (None if rng.random() < MISSING_ADDR_RATE else addr,
            None if has_values and rng.random() < MISSING_TS_RATE else ts)


def choose_events(kind: str, rng: random.Random) -> list[Event]:
    """Events of one record, most severe first."""
    if kind == "normal":
        return [SYS_OK]
    if kind == "partial":
        return [VALUES_OK]
    if kind == "single":
        return [rng.choice(ABNORMAL_EVENTS)]
    # two events must not share a field (BAT_LOW and BAT_CRIT cannot happen together)
    while True:
        first, second = rng.sample(ABNORMAL_EVENTS, 2)
        if not {f.name for f in first.fields} & {f.name for f in second.fields}:
            return sorted([first, second], key=lambda event: SEVERITY_RANK[event.severity])


def choose_context(kind: str, used_names: set[str], rng: random.Random) -> list[Field]:
    while kind == "partial":
        fields = rng.sample(NORMAL_FIELDS, weighted_choice(PARTIAL_COUNT_WEIGHTS, rng))
        if not all(field in fields for field in SYS_OK.fields):  # that would be a full SYS_OK line
            return fields
    available = [field for field in NORMAL_FIELDS if field.name not in used_names]
    return rng.sample(available, weighted_choice(CONTEXT_COUNT_WEIGHTS, rng))


def format_log(codes: list[str], items: list[tuple[str, str, str]], addr: str | None, ts: str | None,
               syntax: str, units: bool = True) -> str:
    """items: (name, value, unit), may be empty if there are codes. Examples:
      bracket: [BAT_CRIT] BAT_VOLT=9.36V ALT=220m | ADDR:0x51CE97 | TS:14:45:22
      kv:      BAT_CRIT; BAT_VOLT: 9.36 V, ALT: 220 m; addr: 0x51CE97; ts: 14:45:22
      json:    {"event": "BAT_CRIT", "BAT_VOLT": 9.36, "ALT": 220, "addr": "0x51CE97", "ts": "14:45:22"}
    """
    if syntax == "bracket":
        tag = f"[{'|'.join(codes)}]" if codes else ""
        fields = " ".join(f"{name}={value}{unit if units else ''}" for name, value, unit in items)
        parts = [" ".join(part for part in (tag, fields) if part)]
        if addr:
            parts.append(f"ADDR:{addr}")
        if ts:
            parts.append(f"TS:{ts}")
        return " | ".join(parts)
    if syntax == "kv":
        tag = "+".join(codes)
        fields = ", ".join(f"{name}: {value} {unit if units else ''}".rstrip() for name, value, unit in items)
        parts = [part for part in (tag, fields) if part]
        if addr:
            parts.append(f"addr: {addr}")
        if ts:
            parts.append(f"ts: {ts}")
        return "; ".join(parts)
    if syntax == "json":
        # built by hand: json.dumps would turn 9.30 into 9.3; no units in JSON
        pairs = []
        if codes:
            quoted = [f'"{code}"' for code in codes]
            pairs.append(f'"event": {quoted[0]}' if len(codes) == 1 else f'"event": [{", ".join(quoted)}]')
        pairs += [f'"{name}": {value}' for name, value, _ in items]
        if addr:
            pairs.append(f'"addr": "{addr}"')
        if ts:
            pairs.append(f'"ts": "{ts}"')
        return "{" + ", ".join(pairs) + "}"
    raise ValueError(f"unknown syntax: {syntax}")


def make_event_record(kind: str, rng: random.Random) -> tuple[dict, str]:
    """Returns the record and its line without address/time stamp (used to avoid repeats)."""
    events = choose_events(kind, rng)
    tagged = rng.random() >= (PARTIAL_UNTAGGED_RATE if kind == "partial" else UNTAGGED_RATE)
    # only the code tells about a fault written without its value
    without_value = [tagged and event.severity != INFO and rng.random() < NO_VALUE_RATE for event in events]
    event_fields = [field for event, skip in zip(events, without_value) if not skip for field in event.fields]
    values = {field.name: random_number(field, rng) for field in event_fields}
    used_names = {field.name for event in events for field in event.fields}
    context_fields = choose_context(kind, used_names, rng)
    context = {field.name: random_number(field, rng) for field in context_fields}

    items = [(field.name, values[field.name], field.unit) for field in event_fields]
    items += [(field.name, context[field.name], field.unit) for field in context_fields]
    rng.shuffle(items)

    syntax = weighted_choice(SYNTAX_WEIGHTS, rng)
    units = rng.random() >= UNITLESS_RATE
    tag = [event.log_code or event.code for event in events] if tagged else []
    addr, ts = random_meta(rng, has_values=bool(items))

    template_ids = [rng.randrange(len(event.templates_for(values))) for event in events]
    target = " ".join(
        event.templates_for(values)[template_id].format(**values)
        for event, template_id in zip(events, template_ids)
    )
    record = {
        "log": format_log(tag, items, addr, ts, syntax, units),
        "target": target,
        "events": [event.code for event in events],
        "values": values,
        "context": context,
        "template_ids": template_ids,
        "severity": events[0].severity,
        "syntax": syntax,
        "tagged": tagged,
    }
    return record, format_log(tag, items, None, None, syntax, units)


def random_word(rng: random.Random) -> str:
    while True:
        if rng.random() < 0.3:
            word = rng.choice(FILLER_WORDS)
        else:
            word = "".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(2, 10)))
        if word.upper() not in KNOWN_NAMES:
            return word


def make_unknown_record(rng: random.Random) -> tuple[dict, str]:
    """Unknown sensors or free text; the target is always UNKNOWN_TARGET."""
    if rng.random() < 0.5:
        fields = rng.sample(UNKNOWN_FIELDS, rng.randint(1, 3))
        items = [(field.name, random_number(field, rng), field.unit) for field in fields]
        tagged = rng.random() >= UNTAGGED_RATE
        if tagged and rng.random() < NO_VALUE_RATE:  # an unknown code alone: "[FUEL_LOW] | TS:..."
            items = []
        syntax = weighted_choice(SYNTAX_WEIGHTS, rng)
        units = rng.random() >= UNITLESS_RATE
        tag = [rng.choice(UNKNOWN_CODES)] if tagged else []
        addr, ts = random_meta(rng, has_values=bool(items))
        log = format_log(tag, items, addr, ts, syntax, units)
        content = format_log(tag, items, None, None, syntax, units)
    else:
        tagged, syntax = False, "text"
        log = content = " ".join(random_word(rng) for _ in range(rng.randint(1, 6)))
    record = {
        "log": log,
        "target": UNKNOWN_TARGET,
        "events": [UNKNOWN_CODE],
        "values": {},
        "context": {},
        "template_ids": [],
        "severity": UNKNOWN_SEVERITY,
        "syntax": syntax,
        "tagged": tagged,
    }
    return record, content


def generate_dataset(n: int, seed: int) -> list[dict]:
    """Same seed -> same records. No two records share a line content."""
    validate_events()
    rng = random.Random(seed)
    records, seen = [], set()
    while len(records) < n:
        kind = weighted_choice(KIND_WEIGHTS, rng)
        record, content = make_unknown_record(rng) if kind == "unknown" else make_event_record(kind, rng)
        if content in seen:
            continue
        seen.add(content)
        records.append({"id": len(records), **record})
    return records


def summarize(records: list[dict]) -> None:
    """Print only numbers: Turkish letters can crash print() when Windows sends the output to a file."""
    print(f"records : {len(records)}")
    for key in ("syntax", "tagged"):
        counts = Counter(record[key] for record in records)
        print(f"{key:8s}: " + ", ".join(f"{value}={count}" for value, count in counts.most_common()))
    print(f"compound: {sum(len(record['events']) == 2 for record in records)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the clean synthetic telemetry dataset.")
    parser.add_argument("--n", type=int, default=60_000, help="number of records (default: 60000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--out", type=Path, default=Path("data/raw/generated.jsonl"),
                        help="output file (default: data/raw/generated.jsonl)")
    args = parser.parse_args()

    records = generate_dataset(args.n, args.seed)
    write_jsonl(records, args.out)
    print(f"Wrote {len(records)} records to {args.out}\n")
    summarize(records)


if __name__ == "__main__":
    main()
