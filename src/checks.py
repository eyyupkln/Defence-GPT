"""Checks on a model output, shown as warnings by the app and counted by the external test."""

import re

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# digits that are not measured values: dates, time stamps and hex addresses
NOT_VALUES = re.compile(r"\d{4}-\d{2}-\d{2}T?|\d{1,2}:\d{2}:\d{2}(?:\.\d+)?Z?|0x[0-9A-Fa-f]+")


def log_numbers(log: str) -> set[str]:
    """The numbers written in a log line, without dates, time stamps and addresses."""
    return set(NUMBER.findall(NOT_VALUES.sub(" ", log)))


def numbers_not_in_log(log: str, output: str) -> list[str]:
    """Numbers of the output that the log does not contain, e.g. a time stamp read as a value."""
    allowed = log_numbers(log)
    return [number for number in NUMBER.findall(output) if number not in allowed]
