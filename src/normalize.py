"""Text and log normalisation, used by the cleaning step and by the app
(the app must normalise its input the same way as the training data)."""

import json
import re
import unicodedata
from dataclasses import dataclass

from src.events import EVENTS_BY_CODE, NORMAL_BY_NAME
from src.generate_data import KNOWN_NAMES, format_log

# UTF-8 read as Windows-1252 starts with one of these: "İ" -> "Ä°", "ş" -> "ÅŸ", "°" -> "Â°"
MOJIBAKE_MARKERS = re.compile("[ÂÃÄÅÌ]")


def repair_mojibake(text: str) -> str:
    """ "KRÄ°TÄ°K" -> "KRİTİK". Text that does not convert back is returned unchanged."""
    if not MOJIBAKE_MARKERS.search(text):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def fix_encoding(text: str) -> str:
    # NFC joins decomposed letters: "s" + U+0327 -> "ş"
    return unicodedata.normalize("NFC", repair_mojibake(text))


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def normalize_text(text: str) -> str:
    return collapse_whitespace(fix_encoding(text))


TURKISH_TO_ASCII = str.maketrans("çğıöşü", "cgiosu")


def fold(text: str) -> str:
    """Key for comparing texts: "KRİTİK", "kri̇ti̇k" and "kritik" all give "kritik".

    str.lower() turns "İ" into "i" + U+0307, so that dot is removed. Only used for
    comparing; targets themselves are never lowercased.
    """
    text = unicodedata.normalize("NFC", text).lower().replace("̇", "")
    return text.translate(TURKISH_TO_ASCII)


NAME = re.compile(r"[A-Za-z][A-Za-z_]*")


def contains_known_name(text: str) -> bool:
    return any(word.upper() in KNOWN_NAMES for word in NAME.findall(text))


LOG_SIGNS = set("=:;{[|")  # never appear in free text


def looks_like_log(text: str) -> bool:
    return any(char in LOG_SIGNS for char in text)


@dataclass
class ParsedLog:
    syntax: str             # "bracket", "kv" or "json"
    codes: list[str]        # tag codes ([] = untagged)
    fields: dict[str, str]  # field name -> value text
    units: dict[str, str]   # field name -> canonical unit ("" = no unit)
    addr: str | None
    ts: str | None
    known: bool = True      # False: only names this model does not know


# unit spellings seen in the collected logs (lower case)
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
BRACKET_TAG = re.compile(r"\[([A-Za-z_|]+)\](?: |$)")  # followed by the fields or by nothing
BRACKET_FIELD = re.compile(rf"({NAME.pattern})=({NUMBER})(\S*)")
KV_FIELD = re.compile(rf"({NAME.pattern}): ({NUMBER})(?: (\S+))?")
ADDR = re.compile(r"0x[0-9A-Fa-f]{6}")
TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d")


class _Number(str):
    """A JSON number kept as text, so 9.30 stays "9.30"."""


def _codes(names: list) -> list[str]:
    if not names or not all(isinstance(name, str) and not isinstance(name, _Number) and NAME.fullmatch(name)
                            for name in names):
        raise ValueError("bad tag")
    codes = [name.upper() for name in names]
    if len(set(codes)) != len(codes):
        raise ValueError("repeated event code")
    return codes


def _fields(triples) -> tuple[dict[str, str], dict[str, str]]:
    """Check (name, value, unit) triples. Units must be all present or all missing;
    otherwise the line was cut or garbled."""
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
    if 0 < len(written) < len(takes_unit):
        raise ValueError("units on only some values")
    return values, units


def _meta(parts: list[str], separator: str) -> tuple[str | None, str | None]:
    """Optional address and time stamp, in this order."""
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
    matches = [BRACKET_FIELD.fullmatch(token) for token in head.split(" ")] if head else []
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
    values, units = {}, {}
    if segments and not segments[0].lower().startswith(("addr:", "ts:")):  # the fields
        matches = [KV_FIELD.fullmatch(item) for item in segments[0].split(", ")]
        if not all(matches):
            raise ValueError("unreadable field")
        values, units = _fields((m.group(1), m.group(2), m.group(3) or "") for m in matches)
        segments = segments[1:]
    addr, ts = _meta(segments, ": ")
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
    """Read a log line; None if it is not valid. Letter case and unit spelling may
    vary, everything else is strict. Known and unknown names mixed -> None."""
    if line.startswith("{"):
        parser = _parse_json
    elif line.startswith("[") or "=" in line:
        parser = _parse_bracket
    else:
        parser = _parse_kv
    try:
        parsed = parser(line)
    except (ValueError, RecursionError):  # JSONDecodeError is a ValueError; RecursionError: JSON nested too deeply
        return None
    if not parsed.codes and not parsed.fields:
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
    """Write the line in canonical form (with_meta=False: without address and time stamp)."""
    items = [(name, value, parsed.units[name]) for name, value in parsed.fields.items()]
    addr, ts = (parsed.addr, parsed.ts) if with_meta else (None, None)
    return format_log(parsed.codes, items, addr, ts, parsed.syntax)


def normalize_log(text: str) -> str:
    """What the app calls before giving a line to the model."""
    text = normalize_text(text)
    parsed = parse_log(text) if looks_like_log(text) else None
    return write_log(parsed) if parsed else text
