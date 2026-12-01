"""Normalisation shared by the cleaning step and the app.

The model is trained on normalised logs, so the app normalises its input with
these same functions before giving it to the model.

Text (logs and targets):
    fix_encoding         repair mojibake, compose letters (Unicode NFC)
    collapse_whitespace  one space between words, none at the ends
    normalize_text       both of the above
Logs:
    looks_like_log       does the text have the structure of a log line?
    parse_log            read a log line written in one of the three syntaxes
    write_log            write a parsed line in canonical form
    normalize_log        normalize_text, then rewrite a readable line in canonical form
Comparing Turkish text:
    fold                 a key that ignores letter case and Turkish letters
"""

import json
import re
import unicodedata
from dataclasses import dataclass

from src.events import EVENTS_BY_CODE, NORMAL_BY_NAME
from src.generate_data import KNOWN_NAMES, format_log

# ---------------- Text ----------------
# When the UTF-8 bytes of Turkish letters, "°", "²" or combining marks are read as
# Windows-1252, the first character becomes one of these: "İ" -> "Ä°", "ş" -> "ÅŸ",
# "ü" -> "Ã¼", "°" -> "Â°", combining cedilla -> "Ì§".
MOJIBAKE_MARKERS = re.compile("[ÂÃÄÅÌ]")


def repair_mojibake(text: str) -> str:
    """Undo UTF-8 text that was read as Windows-1252: "KRÄ°TÄ°K" -> "KRİTİK".

    The repair is kept only if the whole text converts back without an error, so
    text without mojibake is returned unchanged.
    """
    if not MOJIBAKE_MARKERS.search(text):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def fix_encoding(text: str) -> str:
    """Repair mojibake and compose decomposed letters (NFC): "s" + U+0327 -> "ş"."""
    return unicodedata.normalize("NFC", repair_mojibake(text))


def collapse_whitespace(text: str) -> str:
    """Replace every run of spaces and tabs with one space and strip both ends."""
    return " ".join(text.split())


def normalize_text(text: str) -> str:
    """fix_encoding + collapse_whitespace."""
    return collapse_whitespace(fix_encoding(text))


# Turkish letters written as their closest ASCII letter.
TURKISH_TO_ASCII = str.maketrans("çğıöşü", "cgiosu")


def fold(text: str) -> str:
    """A form of the text for comparing, which ignores letter case and Turkish letters.

    "KRİTİK", "kri̇ti̇k", "KRITIK" and "kritik" all become "kritik". Python's str.lower()
    does not follow Turkish rules: it turns "İ" into "i" + a combining dot (U+0307),
    which is removed here. Only used to compare; the text itself is never folded.
    """
    text = unicodedata.normalize("NFC", text).lower().replace("̇", "")
    return text.translate(TURKISH_TO_ASCII)


NAME = re.compile(r"[A-Za-z][A-Za-z_]*")


def contains_known_name(text: str) -> bool:
    """True if the text names a known event code or sensor field, in any letter case."""
    return any(word.upper() in KNOWN_NAMES for word in NAME.findall(text))


# ---------------- Logs ----------------
# Characters that only appear in log lines, never in free text.
LOG_SIGNS = set("=:;{[|")


def looks_like_log(text: str) -> bool:
    """True if the text has the structure of a log line (it contains one of = : ; { [ |)."""
    return any(char in LOG_SIGNS for char in text)


@dataclass
class ParsedLog:
    """The content of one log line."""

    syntax: str             # "bracket", "kv" or "json"
    codes: list[str]        # event codes of the tag in upper case ([] = untagged line)
    fields: dict[str, str]  # field name -> value text, in the order of the line
    units: dict[str, str]   # field name -> unit in canonical spelling ("" = written without unit)
    addr: str | None        # component address, or None if the line has none
    ts: str | None          # time stamp, or None if the line has none
    known: bool = True      # True: only known names; False: only names this model does not know


# Spellings of each unit that appear in collected logs, compared in lower case.
UNIT_SPELLINGS = {
    "V": {"v", "volt", "volts"},
    "A": {"a", "amp", "amps"},
    "°C": {"°c", "ºc", "c", "degc"},
    "°": {"°", "º", "deg"},
    "m": {"m", "mt", "meter", "meters"},
    "m/s": {"m/s", "mps", "m/sec"},
    "m/s/s": {"m/s/s", "m/s²", "m/s2", "mpss"},
    "dBm": {"dbm"},
    "%": {"%", "pct", "percent"},
}
UNIT_BY_SPELLING = {spelling: unit for unit, spellings in UNIT_SPELLINGS.items() for spelling in spellings}

NUMBER = r"-?\d+(?:\.\d+)?"
BRACKET_TAG = re.compile(r"\[([A-Za-z_|]+)\] ")
BRACKET_FIELD = re.compile(rf"({NAME.pattern})=({NUMBER})(\S*)")
KV_FIELD = re.compile(rf"({NAME.pattern}): ({NUMBER})(?: (\S+))?")
ADDR = re.compile(r"0x[0-9A-Fa-f]{6}")
TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d")


class _Number(str):
    """The text of a JSON number exactly as written: 9.30 stays "9.30" (a float would be 9.3)."""


def _codes(names: list) -> list[str]:
    """The event codes of a tag in upper case. Each must be a name and appear only once."""
    if not names or not all(isinstance(name, str) and not isinstance(name, _Number) and NAME.fullmatch(name)
                            for name in names):
        raise ValueError("bad tag")
    codes = [name.upper() for name in names]
    if len(set(codes)) != len(codes):
        raise ValueError("repeated event code")
    return codes


def _fields(triples) -> tuple[dict[str, str], dict[str, str]]:
    """Check (name, value, unit text) triples; return the values and the units by field name.

    A known field must use a spelling of its own unit. An unknown field keeps its unit
    (in canonical spelling if the spelling is known). Either all or none of the values
    that take a unit must have one: a line where only some have it was cut or garbled.
    """
    values, units = {}, {}
    for name, value, unit_text in triples:
        name = name.upper()
        if name in values:
            raise ValueError(f"repeated field {name}")
        unit = UNIT_BY_SPELLING.get(unit_text.lower(), unit_text) if unit_text else ""
        if name in NORMAL_BY_NAME and unit not in ("", NORMAL_BY_NAME[name].unit):
            raise ValueError(f"unit {unit_text!r} does not fit {name}")
        values[name], units[name] = value, unit
    takes_unit = [name for name in values if name not in NORMAL_BY_NAME or NORMAL_BY_NAME[name].unit]
    written = [name for name in takes_unit if units[name]]
    if not values or 0 < len(written) < len(takes_unit):
        raise ValueError("no fields, or units on only some values")
    return values, units


def _meta(parts: list[str], separator: str) -> tuple[str | None, str | None]:
    """Read the address and time stamp parts. Both are optional; the address comes first."""
    addr = ts = None
    for part in parts:
        key, _, value = part.partition(separator)
        if key.lower() == "addr" and addr is None and ts is None and ADDR.fullmatch(value):
            addr = "0x" + value[2:].upper()
        elif key.lower() == "ts" and ts is None and TIME.fullmatch(value):
            ts = value
        else:
            raise ValueError(f"unreadable part {part!r}")
    return addr, ts


def _parse_bracket(line: str) -> ParsedLog:
    """[BAT_CRIT] BAT_VOLT=9.36V ALT=220m | ADDR:0x51CE97 | TS:14:45:22"""
    head, *meta = line.split(" | ")
    codes = []
    tag = BRACKET_TAG.match(head)
    if tag:
        codes, head = _codes(tag.group(1).split("|")), head[tag.end():]
    matches = [BRACKET_FIELD.fullmatch(token) for token in head.split(" ")]
    if not all(matches):
        raise ValueError("unreadable field")
    values, units = _fields(m.groups() for m in matches)
    addr, ts = _meta(meta, ":")
    return ParsedLog("bracket", codes, values, units, addr, ts)


def _parse_kv(line: str) -> ParsedLog:
    """BAT_CRIT; BAT_VOLT: 9.36 V, ALT: 220 m; addr: 0x51CE97; ts: 14:45:22"""
    segments = line.split("; ")
    codes = []
    if ":" not in segments[0]:  # the first segment is the tag
        codes, segments = _codes(segments[0].split("+")), segments[1:]
    if not segments:
        raise ValueError("no fields")
    matches = [KV_FIELD.fullmatch(item) for item in segments[0].split(", ")]
    if not all(matches):
        raise ValueError("unreadable field")
    values, units = _fields((m.group(1), m.group(2), m.group(3) or "") for m in matches)
    addr, ts = _meta(segments[1:], ": ")
    return ParsedLog("kv", codes, values, units, addr, ts)


def _parse_json(line: str) -> ParsedLog:
    """{"event": "BAT_CRIT", "BAT_VOLT": 9.36, "ALT": 220, "addr": "0x51CE97", "ts": "14:45:22"}"""
    data = json.loads(line, parse_float=_Number, parse_int=_Number)
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    items = list(data.items())
    codes = []
    if items and items[0][0].lower() == "event":  # the tag comes first
        value = items[0][1]
        codes, items = _codes(value if isinstance(value, list) else [value]), items[1:]
    field_items = [(key, value) for key, value in items if key.lower() not in ("addr", "ts")]
    meta_items = items[len(field_items):]  # address and time stamp must come last
    if any(key.lower() not in ("addr", "ts") or isinstance(value, _Number) for key, value in meta_items):
        raise ValueError("address and time stamp must come last, as text")
    if not all(NAME.fullmatch(key) and isinstance(value, _Number) for key, value in field_items):
        raise ValueError("a key is not a name or a value is not a number")
    values, units = _fields((key, value, "") for key, value in field_items)
    addr, ts = _meta([f"{key}:{value}" for key, value in meta_items], ":")
    return ParsedLog("json", codes, values, units, addr, ts)


def parse_log(line: str) -> ParsedLog | None:
    """Read a log line (after normalize_text). Returns None if it is not a valid line.

    Tolerant to the letter case of names and to other spellings of units; strict about
    everything else, so cut or garbled lines are rejected. A line must name either only
    known events and fields, or only unknown ones: a mix means the line was garbled.
    """
    if line.startswith("{"):
        parser = _parse_json
    elif "=" in line:
        parser = _parse_bracket
    else:
        parser = _parse_kv
    try:
        parsed = parser(line)
    except ValueError:  # json.JSONDecodeError is a ValueError too
        return None
    names = [*parsed.codes, *parsed.fields]
    if all(code in EVENTS_BY_CODE for code in parsed.codes) and all(name in NORMAL_BY_NAME for name in parsed.fields):
        parsed.known = True
    elif not any(name in KNOWN_NAMES for name in names):
        parsed.known = False
    else:
        return None
    return parsed


def write_log(parsed: ParsedLog, with_meta: bool = True) -> str:
    """Write a parsed line in canonical form, with the generator's own format_log.

    A clean line is written back exactly as it was. with_meta=False leaves out the
    address and the time stamp (used to find repeated lines).
    """
    items = [(name, value, parsed.units[name]) for name, value in parsed.fields.items()]
    addr, ts = (parsed.addr, parsed.ts) if with_meta else (None, None)
    return format_log(parsed.codes, items, addr, ts, parsed.syntax)


def normalize_log(text: str) -> str:
    """The canonical form of a log line, as the model saw it in training.

    Free text (no log structure) is only normalised as text.
    """
    text = normalize_text(text)
    parsed = parse_log(text) if looks_like_log(text) else None
    return write_log(parsed) if parsed else text
