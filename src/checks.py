"""Checks on an explanation: its level and the reasons not to trust it (docs/js/checks.js does the same)."""

import re
from itertools import chain

from src.augment import EVENT_NAMES, FIELD_NAMES
from src.evaluate import NUMBER, described_events
from src.events import CRITICAL, EVENTS_BY_CODE, INFO, SEVERITY_RANK, UNKNOWN_CODE, UNKNOWN_TARGET, WARNING
from src.generate_data import KNOWN_NAMES
from src.normalize import fold, normalize_log, parse_log

# digits that are not measured values: dates, time stamps and hex addresses
NOT_VALUES = re.compile(r"\d{4}-\d{2}-\d{2}T?|\d{1,2}:\d{2}:\d{2}(?:\.\d+)?Z?|0x[0-9A-Fa-f]+")
LEVELS = {CRITICAL: "Critical", WARNING: "Warning", INFO: "Info"}
# the codes and sensor names of the training data, with the other names that augment.py writes
TRAINED_NAMES = {fold(name) for name in chain(KNOWN_NAMES, *FIELD_NAMES.values(), *EVENT_NAMES.values())}


def log_numbers(log: str) -> set[str]:
    """The numbers written in a log line, without dates, time stamps and addresses."""
    return set(NUMBER.findall(NOT_VALUES.sub(" ", log)))


def numbers_not_in_log(log: str, output: str) -> list[str]:
    allowed = log_numbers(log)
    return [number for number in NUMBER.findall(output) if number not in allowed]


def level_of(output: str) -> tuple[str, list[str]]:
    """The level of an explanation and the events it names, e.g. ("Critical", ["BAT_CRIT"])."""
    codes = described_events(output)
    if codes == [UNKNOWN_CODE]:
        return "Unknown", []
    if not codes:
        return "", []
    return LEVELS[min((EVENTS_BY_CODE[code].severity for code in codes), key=SEVERITY_RANK.get)], codes


def warnings_for(log: str, output: str) -> list[str]:
    """What the reader should know before trusting the explanation of a log line."""
    warnings = []
    invented = numbers_not_in_log(log, output)
    if invented:
        warnings.append(f"Number not in the log: {', '.join(invented)}. Do not trust this explanation.")
    if UNKNOWN_TARGET in output:
        return warnings
    parsed = parse_log(normalize_log(log))
    if parsed is None:
        warnings.append("Unfamiliar log format: the model is wrong more often here.")
    elif not any(fold(name) in TRAINED_NAMES for name in [*parsed.codes, *parsed.fields]):
        warnings.append("Names not seen in training: the model is wrong more often here.")
    return warnings
