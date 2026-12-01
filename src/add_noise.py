"""Add the noise of a real log collection pipeline to the clean records.

Real collected logs are messy: different firmware versions write keys and units
differently, the radio link cuts or garbles lines, the logger stores some lines
twice, text is read with the wrong encoding, and the people who write the
explanations make mistakes. This step adds these problems to a copy of the clean
data on purpose and remembers exactly what it changed. The cleaning step only gets
the noisy (id, log, target) records, and its decisions are checked against this
ground truth afterwards.

Input:  data/raw/generated.jsonl   clean records from generate_data.py
Output: data/raw/collected.jsonl   {id, log, target}: the only file the cleaning step reads
        data/raw/noise_truth.jsonl {id, source_id, noise, duplicate_of}: used only to measure
                                   the cleaning step; the cleaning code never reads it

Run from the repository root:
    python -m src.add_noise --seed 42
"""

import argparse
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from src.data_io import read_jsonl, write_jsonl
from src.events import EVENTS, UNKNOWN_CODE, UNKNOWN_TARGET
from src.generate_data import draw_value

# Probability of each kind of noise, and what the cleaning step should do with a
# record that has it: "fix" (repair it and keep the record) or "drop" (remove it).
NOISE = {
    # firmware and logger differences
    "key_case": (0.10, "fix"),         # bat_volt=9.36V, Bat_Volt=9.36V
    "unit_variant": (0.10, "fix"),     # 9.36volt, 83.0degC, 23pct
    "whitespace": (0.05, "fix"),       # extra spaces and tabs
    # lossy radio link
    "truncated": (0.03, "drop"),       # end of the line lost: [BAT_CRIT] BAT_VOLT=9.3
    "garbled": (0.03, "drop"),         # characters replaced: BAT_V#LT=9.36V
    # encoding problems
    "log_mojibake": (0.03, "fix"),     # UTF-8 read as Windows-1252: 83.0°C -> 83.0Â°C
    "target_mojibake": (0.03, "fix"),  # KRİTİK -> KRÄ°TÄ°K
    "target_nfd": (0.03, "fix"),       # ş stored as s + combining cedilla (looks the same)
    # annotation style
    "target_ascii": (0.03, "fix"),     # Turkish letters typed as ASCII: Islemci sicakligi
    "target_case": (0.03, "fix"),      # whole target in lower/upper case, non-Turkish rules
    # annotation errors
    "wrong_number": (0.02, "drop"),    # a digit of a value mistyped in the target
    "wrong_event": (0.01, "drop"),     # the target belongs to another event
    "empty": (0.005, "drop"),          # empty log or empty target after export
}
DUPLICATE_RATE = 0.04        # the same line stored twice
NEAR_DUPLICATE_RATE = 0.02   # the same line received again with a later time stamp

# What the cleaning step should do for each flag (used to measure the cleaning step).
ACTION = {name: action for name, (_, action) in NOISE.items()} | {"duplicate": "drop", "near_duplicate": "drop"}

# Event codes, field names, ADDR and TS: upper-case words of two or more letters.
IDENTIFIER = re.compile(r"\b[A-Z][A-Z_]*[A-Z]\b")

# Other spellings of each unit that real loggers use. Longer units come first, so
# that "m/s/s" is not read as "m". "º" is the ordinal sign, a look-alike of "°".
UNIT_VARIANTS = {
    "m/s/s": ["M/S/S", "m/s²", "mpss"],
    "m/s": ["M/S", "mps", "m/sec"],
    "dBm": ["dbm", "DBM"],
    "°C": ["C", "degC", "°c", "ºC"],
    "°": ["deg", "DEG", "º"],
    "V": ["v", "volt", "Volt"],
    "A": ["a", "amp", "Amp"],
    "m": ["M", "meter", "mt"],
    "%": ["pct", "PCT", "percent"],
}
# A number followed by one of the units above (optionally after a space).
NUMBER_UNIT = re.compile(r"(-?\d+(?:\.\d+)?)( ?)(" + "|".join(re.escape(unit) for unit in UNIT_VARIANTS) + r")(?![\w/])")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
TIME = re.compile(r"(\d\d):(\d\d):(\d\d)")
JUNK = "#?~*@!^&�0123456789"  # � is "�", the replacement character of failed decoding
TURKISH_TO_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


# ---------------- Log noise ----------------
def key_case(log: str, rng: random.Random) -> str:
    """Write event codes and field names in another letter case, as another firmware might."""
    style = rng.choice(["lower", "title", "mixed"])
    if style == "lower":
        return IDENTIFIER.sub(lambda m: m.group().lower(), log)
    if style == "title":
        return IDENTIFIER.sub(lambda m: m.group().title(), log)
    return IDENTIFIER.sub(lambda m: "".join(c.lower() if rng.random() < 0.5 else c for c in m.group()), log)


def unit_variant(log: str, rng: random.Random) -> str:
    """Write some units in another spelling (each unit with probability 1/2, at least one)."""
    matches = list(NUMBER_UNIT.finditer(log))
    if not matches:
        return log
    chosen = [m for m in matches if rng.random() < 0.5] or [rng.choice(matches)]
    for m in reversed(chosen):  # right to left, so the earlier positions stay valid
        log = log[:m.start(3)] + rng.choice(UNIT_VARIANTS[m.group(3)]) + log[m.end(3):]
    return log


def whitespace(log: str, rng: random.Random) -> str:
    """Replace single spaces with longer runs of spaces or tabs; add spaces at the ends."""
    words = log.split(" ")
    out = words[0] + "".join(rng.choice([" ", " ", "  ", "   ", "\t"]) + word for word in words[1:])
    if rng.random() < 0.5:
        out = " " + out
    if rng.random() < 0.5:
        out += "  "
    return out if out != log else log + "\t"


def mojibake(text: str) -> str:
    """Encoding error: the UTF-8 bytes of the text are read as Windows-1252 ("ş" -> "ÅŸ").

    ASCII text does not change. If the bytes cannot be read as Windows-1252, the text is kept.
    """
    try:
        return text.encode("utf-8").decode("cp1252")
    except UnicodeDecodeError:
        return text


def truncated(log: str, rng: random.Random) -> str:
    """The radio link loses the end of the line."""
    if len(log) < 6:
        return log
    return log[:rng.randint(len(log) // 3, len(log) - 1)]


def garbled(log: str, rng: random.Random) -> str:
    """Bit errors on the radio link replace one to three characters."""
    chars = list(log)
    for position in rng.sample(range(len(chars)), min(len(chars), rng.randint(1, 3))):
        chars[position] = rng.choice([c for c in JUNK if c != chars[position]])
    return "".join(chars)


# ---------------- Target noise ----------------
def wrong_event(record: dict, rng: random.Random) -> str:
    """The annotator writes the explanation of another event (or calls a known event unknown)."""
    if record["events"] != [UNKNOWN_CODE] and rng.random() < 0.2:
        return UNKNOWN_TARGET
    event = rng.choice([event for event in EVENTS if event.code not in record["events"]])
    values = {field.name: draw_value(field, rng) for field in event.fields}
    return rng.choice(event.templates).format(**values)


def wrong_number(target: str, rng: random.Random) -> str:
    """The annotator mistypes one digit of one value."""
    numbers = list(NUMBER.finditer(target))
    if not numbers:
        return target
    m = rng.choice(numbers)
    position = rng.choice([i for i in range(m.start(), m.end()) if target[i] in "0123456789"])
    new_digit = rng.choice([d for d in "0123456789" if d != target[position]])
    return target[:position] + new_digit + target[position + 1:]


def target_case(target: str, rng: random.Random) -> str:
    """The whole target in lower or upper case, with Python's default (non-Turkish) rules.

    This reproduces a real Turkish text problem: "KRİTİK".lower() gives "kri̇ti̇k"
    (i + a combining dot) and "işlemci".upper() gives "IŞLEMCI" (I instead of İ).
    """
    return target.lower() if rng.random() < 0.5 else target.upper()


def target_ascii(target: str) -> str:
    """Turkish letters typed without a Turkish keyboard: ç ğ ı ö ş ü -> c g i o s u."""
    return target.translate(TURKISH_TO_ASCII)


def target_nfd(target: str) -> str:
    """Letters stored decomposed (Unicode NFD), e.g. "ş" as "s" + U+0327. It looks the same."""
    return unicodedata.normalize("NFD", target)


# ---------------- Applying the noise ----------------
def maybe(name: str, noise_function, text: str, flags: list[str], rng: random.Random) -> str:
    """Apply one kind of noise with its probability. The flag is kept only if the text changed."""
    if rng.random() >= NOISE[name][0]:
        return text
    new_text = noise_function(text)
    if new_text != text:
        flags.append(name)
    return new_text


def noisy_copy(record: dict, rng: random.Random) -> tuple[str, str, list[str]]:
    """Return the noisy log, the noisy target and the names of the noise that was added."""
    flags = []
    log, target = record["log"], record["target"]
    # The log: firmware differences first, then the radio link (the order they happen in).
    log = maybe("key_case", lambda text: key_case(text, rng), log, flags, rng)
    log = maybe("unit_variant", lambda text: unit_variant(text, rng), log, flags, rng)
    log = maybe("whitespace", lambda text: whitespace(text, rng), log, flags, rng)
    log = maybe("log_mojibake", mojibake, log, flags, rng)
    log = maybe("truncated", lambda text: truncated(text, rng), log, flags, rng)
    log = maybe("garbled", lambda text: garbled(text, rng), log, flags, rng)
    # The target: annotation errors and style first, then encoding problems at export.
    target = maybe("wrong_event", lambda text: wrong_event(record, rng), target, flags, rng)
    target = maybe("wrong_number", lambda text: wrong_number(text, rng), target, flags, rng)
    target = maybe("target_case", lambda text: target_case(text, rng), target, flags, rng)
    target = maybe("target_ascii", target_ascii, target, flags, rng)
    target = maybe("target_nfd", target_nfd, target, flags, rng)
    target = maybe("target_mojibake", mojibake, target, flags, rng)
    # An export bug leaves the log or the target empty.
    if rng.random() < NOISE["empty"][0]:
        if rng.random() < 0.5:
            log = ""
        else:
            target = ""
        flags.append("empty")
    return log, target, flags


def later_time(log: str, rng: random.Random) -> str | None:
    """The same line with its time stamp 1-5 seconds later (None if it has no time stamp)."""
    m = TIME.search(log)
    if m is None:
        return None
    hours, minutes, seconds = (int(part) for part in m.groups())
    total = (hours * 3600 + minutes * 60 + seconds + rng.randint(1, 5)) % 86400
    new_time = f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"
    return log[:m.start()] + new_time + log[m.end():]


def add_noise(records: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Return the collected (noisy) records and the ground truth of what was changed."""
    # A string seed gives this step its own random stream, unrelated to the
    # generator's, while the whole pipeline still uses one seed number.
    rng = random.Random(f"add_noise-{seed}")
    collected, truth = [], []

    def store(log: str, target: str, source_id: int, flags: list[str], duplicate_of: int | None = None) -> int:
        raw_id = len(collected)
        collected.append({"id": raw_id, "log": log, "target": target})
        truth.append({"id": raw_id, "source_id": source_id, "noise": flags, "duplicate_of": duplicate_of})
        return raw_id

    for record in records:
        log, target, flags = noisy_copy(record, rng)
        raw_id = store(log, target, record["id"], flags)
        # The logger sometimes stores the same line again right after the first one.
        if rng.random() < DUPLICATE_RATE:
            store(log, target, record["id"], flags + ["duplicate"], raw_id)
        elif rng.random() < NEAR_DUPLICATE_RATE:
            later_log = later_time(log, rng)
            if later_log is not None:
                store(later_log, target, record["id"], flags + ["near_duplicate"], raw_id)
    return collected, truth


def expected_action(flags: list[str]) -> str:
    """What a perfect cleaning step does with a record: "drop", "fix" or "keep"."""
    actions = {ACTION[flag] for flag in flags}
    return "drop" if "drop" in actions else "fix" if "fix" in actions else "keep"


def visible(text: str) -> str:
    """Show invisible differences: tabs as \\t and combining marks as <U+XXXX>."""
    return "".join("\\t" if c == "\t" else f"<U+{ord(c):04X}>" if unicodedata.combining(c) else c for c in text)


def summarize(clean: list[dict], collected: list[dict], truth: list[dict]) -> None:
    """Print the noise counts and one before/after example per kind of noise."""
    print(f"clean records    : {len(clean)}")
    print(f"collected records: {len(collected)} (duplicates included)")
    names = [*NOISE, "duplicate", "near_duplicate"]
    flags = Counter(flag for item in truth for flag in item["noise"])
    print("noise counts     : " + ", ".join(f"{name}={flags[name]}" for name in names))
    actions = Counter(expected_action(item["noise"]) for item in truth)
    print("expected actions : " + ", ".join(f"{action}={actions[action]}" for action in ("keep", "fix", "drop")))
    print("\nOne example per kind of noise (before -> after):")
    clean_by_id = {record["id"]: record for record in clean}
    for name in names:
        item = next((item for item in truth if item["noise"] == [name]), None)  # only this noise
        if item is None:
            continue
        before, after = clean_by_id[item["source_id"]], collected[item["id"]]
        field = "target" if name.startswith(("target", "wrong")) else "log"
        if name == "empty":
            field = "log" if after["log"] == "" else "target"
        print(f"  {name} ({field}):\n    {visible(before[field])}\n    {visible(after[field])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add realistic collection noise to the clean dataset.")
    parser.add_argument("--inp", type=Path, default=Path("data/raw/generated.jsonl"), help="clean records")
    parser.add_argument("--out", type=Path, default=Path("data/raw/collected.jsonl"), help="noisy records")
    parser.add_argument("--truth", type=Path, default=Path("data/raw/noise_truth.jsonl"), help="ground truth")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    args = parser.parse_args()

    clean = read_jsonl(args.inp)
    collected, truth = add_noise(clean, args.seed)
    write_jsonl(collected, args.out)
    write_jsonl(truth, args.truth)
    print(f"Wrote {args.out} and {args.truth}\n")
    summarize(clean, collected, truth)


if __name__ == "__main__":
    main()
