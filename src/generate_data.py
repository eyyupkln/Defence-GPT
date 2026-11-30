"""Generate the clean synthetic telemetry dataset.

Each record pairs one raw log line with its Turkish explanation (the target).
The records are clean: the noise of a real collection pipeline is added by a
later step, so that the cleaning step can be measured against this ground truth.

Run from the repository root:
    python -m src.generate_data --n 60000 --seed 42 --out data/raw/generated.jsonl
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

# ---------------- Dataset composition ----------------
# Share of each kind of record:
#   single   - one abnormal event         normal  - SYS_OK, all values normal
#   compound - two abnormal events        unknown - input that describes no known event
KIND_WEIGHTS = {"single": 0.57, "compound": 0.20, "normal": 0.20, "unknown": 0.03}

# Share of each log syntax (examples in format_log). "bracket" is the main one.
SYNTAX_WEIGHTS = {"bracket": 0.50, "kv": 0.25, "json": 0.25}

# Share of lines written without the event code. The model then has to infer the
# event from the values, using the gaps between the normal and the event ranges.
UNTAGGED_RATE = 0.25

# How many normal-range context fields are added to a line, and how often.
CONTEXT_COUNT_WEIGHTS = {0: 0.30, 1: 0.30, 2: 0.25, 3: 0.15}

# ---------------- Unknown input ----------------
# Events and sensors this model does not know (systems an electric UAV does not have).
UNKNOWN_CODES = ("FUEL_LOW", "HYD_FAIL", "OIL_HOT", "SERVO_ERR", "CAM_FAULT", "GEAR_STUCK", "PAYLOAD_ERR")
UNKNOWN_FIELDS = (
    Field("FUEL_LVL", "%", 0, 100, 0),
    Field("HYD_PRESS", "bar", 50, 250, 0),
    Field("OIL_TEMP", "°C", 40.0, 140.0, 1),
    Field("SERVO_PWM", "us", 900, 2100, 0),
    Field("CAM_TILT", "°", -90, 30, 0),
    Field("PAYLOAD", "kg", 0.0, 5.0, 1),
)
# Everyday words someone might type into the app instead of a log line.
FILLER_WORDS = ("merhaba", "test", "deneme", "hello", "rapor", "durum", "kontrol", "veri")

ABNORMAL_EVENTS = tuple(event for event in EVENTS if event.severity != INFO)
NORMAL_EVENT = EVENTS_BY_CODE["SYS_OK"]
# Every known event code and field name; random text must not contain any of them.
KNOWN_NAMES = frozenset([event.code for event in EVENTS] + [field.name for field in NORMAL_FIELDS])


def weighted_choice(weights: dict, rng: random.Random):
    """Pick a key of `weights` with probability proportional to its value."""
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def draw_value(field: Field, rng: random.Random) -> str:
    """Draw a value of `field` and return it as text, exactly as it will appear in the log.

    The value is drawn as a whole number of steps (1, 0.1 or 0.01, depending on
    `decimals`), so every value that can be written in the range is equally likely.
    Example: BAT_VOLT 9.9-10.49 with 2 decimals -> randint(990, 1049) -> 1003 -> "10.03".
    """
    scale = 10 ** field.decimals
    steps = rng.randint(round(field.low * scale), round(field.high * scale))
    return f"{steps / scale:.{field.decimals}f}"


def random_addr_ts(rng: random.Random) -> tuple[str, str]:
    """A random component address and time stamp. The explanation never mentions them."""
    addr = f"0x{rng.randrange(0x1000000):06X}"
    ts = f"{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}"
    return addr, ts


def choose_events(kind: str, rng: random.Random) -> list[Event]:
    """Pick the events of one record, most severe first."""
    if kind == "normal":
        return [NORMAL_EVENT]
    if kind == "single":
        return [rng.choice(ABNORMAL_EVENTS)]
    # compound: two abnormal events that do not share a sensor field
    # (e.g. BAT_LOW and BAT_CRIT cannot happen at the same time).
    while True:
        first, second = rng.sample(ABNORMAL_EVENTS, 2)
        if not {f.name for f in first.fields} & {f.name for f in second.fields}:
            return sorted([first, second], key=lambda event: SEVERITY_RANK[event.severity])


def choose_context(used_names: set[str], rng: random.Random) -> list[Field]:
    """Pick normal-range fields that are not already in the line."""
    available = [field for field in NORMAL_FIELDS if field.name not in used_names]
    return rng.sample(available, weighted_choice(CONTEXT_COUNT_WEIGHTS, rng))


def format_log(codes: list[str], items: list[tuple[str, str, str]], addr: str, ts: str, syntax: str) -> str:
    """Write one log line in the given syntax.

    codes: event codes for the tag ([] for an untagged line)
    items: (field name, value text, unit) in the order they appear in the line
    The same content in the three syntaxes:
      bracket: [BAT_CRIT] BAT_VOLT=9.36V ALT=220m | ADDR:0x51CE97 | TS:14:45:22
      kv:      BAT_CRIT; BAT_VOLT: 9.36 V, ALT: 220 m; addr: 0x51CE97; ts: 14:45:22
      json:    {"event": "BAT_CRIT", "BAT_VOLT": 9.36, "ALT": 220, "addr": "0x51CE97", "ts": "14:45:22"}
    """
    if syntax == "bracket":
        tag = f"[{'|'.join(codes)}] " if codes else ""
        fields = " ".join(f"{name}={value}{unit}" for name, value, unit in items)
        return f"{tag}{fields} | ADDR:{addr} | TS:{ts}"
    if syntax == "kv":
        tag = f"{'+'.join(codes)}; " if codes else ""
        # rstrip() removes the trailing space of fields without a unit (e.g. "GPS_SAT: 2")
        fields = ", ".join(f"{name}: {value} {unit}".rstrip() for name, value, unit in items)
        return f"{tag}{fields}; addr: {addr}; ts: {ts}"
    if syntax == "json":
        # Units are left out, as in most JSON telemetry. Numbers keep their exact text
        # (json.dumps would turn 9.30 into 9.3), so the line is built by hand.
        pairs = []
        if codes:
            quoted = [f'"{code}"' for code in codes]
            pairs.append(f'"event": {quoted[0]}' if len(codes) == 1 else f'"event": [{", ".join(quoted)}]')
        pairs += [f'"{name}": {value}' for name, value, _ in items]
        pairs += [f'"addr": "{addr}"', f'"ts": "{ts}"']
        return "{" + ", ".join(pairs) + "}"
    raise ValueError(f"unknown syntax: {syntax}")


def make_event_record(kind: str, rng: random.Random) -> dict:
    """A record for one or two known events (kind: single, compound or normal)."""
    events = choose_events(kind, rng)
    event_fields = [field for event in events for field in event.fields]
    values = {field.name: draw_value(field, rng) for field in event_fields}
    context_fields = choose_context(set(values), rng)
    context = {field.name: draw_value(field, rng) for field in context_fields}

    # The field order is shuffled, so the model cannot rely on where a field stands.
    items = [(field.name, values[field.name], field.unit) for field in event_fields]
    items += [(field.name, context[field.name], field.unit) for field in context_fields]
    rng.shuffle(items)

    tagged = rng.random() >= UNTAGGED_RATE
    syntax = weighted_choice(SYNTAX_WEIGHTS, rng)
    codes = [event.code for event in events]
    addr, ts = random_addr_ts(rng)

    # One template per event; the sentences follow the event order (most severe first).
    template_ids = [rng.randrange(len(event.templates)) for event in events]
    target = " ".join(
        event.templates[template_id].format(**{field.name: values[field.name] for field in event.fields})
        for event, template_id in zip(events, template_ids)
    )
    return {
        "log": format_log(codes if tagged else [], items, addr, ts, syntax),
        "target": target,
        "events": codes,
        "values": values,
        "context": context,
        "template_ids": template_ids,
        "severity": events[0].severity,  # events are sorted, so the first is the most severe
        "syntax": syntax,
        "tagged": tagged,
    }


def random_word(rng: random.Random) -> str:
    """A filler word or a random string that is not a known event code or field name."""
    while True:
        if rng.random() < 0.3:
            word = rng.choice(FILLER_WORDS)
        else:
            word = "".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(2, 10)))
        if word.upper() not in KNOWN_NAMES:
            return word


def make_unknown_record(rng: random.Random) -> dict:
    """A record whose input describes no known event; its target is always UNKNOWN_TARGET."""
    if rng.random() < 0.5:
        # Unknown sensors, written like a real log line.
        fields = rng.sample(UNKNOWN_FIELDS, rng.randint(1, 3))
        items = [(field.name, draw_value(field, rng), field.unit) for field in fields]
        tagged = rng.random() >= UNTAGGED_RATE
        syntax = weighted_choice(SYNTAX_WEIGHTS, rng)
        addr, ts = random_addr_ts(rng)
        log = format_log([rng.choice(UNKNOWN_CODES)] if tagged else [], items, addr, ts, syntax)
    else:
        # Text that is not a log line at all, e.g. a word typed into the app.
        tagged, syntax = False, "text"
        log = " ".join(random_word(rng) for _ in range(rng.randint(1, 6)))
    return {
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


def generate_dataset(n: int, seed: int) -> list[dict]:
    """Generate `n` clean records. The same seed always gives exactly the same records.

    All randomness comes from one random.Random(seed) object, and nothing depends on
    the iteration order of a set (which changes between Python runs).
    """
    validate_events()
    rng = random.Random(seed)
    records = []
    for index in range(n):
        kind = weighted_choice(KIND_WEIGHTS, rng)
        record = make_unknown_record(rng) if kind == "unknown" else make_event_record(kind, rng)
        records.append({"id": index, **record})
    return records


def summarize(records: list[dict]) -> None:
    """Print a short overview. The full statistics come from the statistics script."""
    print(f"records : {len(records)}")
    for key in ("severity", "syntax", "tagged"):
        counts = Counter(record[key] for record in records)
        print(f"{key:8s}: " + ", ".join(f"{value}={count}" for value, count in counts.most_common()))
    print(f"compound: {sum(len(record['events']) == 2 for record in records)}")
    print("\nOne example per syntax:")
    for syntax in (*SYNTAX_WEIGHTS, "text"):
        example = next((record for record in records if record["syntax"] == syntax), None)
        if example:
            print(f"  [{syntax}] {example['log']}\n      -> {example['target']}")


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
