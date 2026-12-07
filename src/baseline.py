"""Rule-based systems to compare the model with.

code_lookup needs the event code in the log and fills in a template.
full_rules also infers the event from the value ranges in events.py. The data was
generated with the same ranges, so it solves this data completely.
"""

from src.clean_data import SYS_OK, VALUES_OK, is_unknown_input, render_target, step_log_format, step_values
from src.events import EVENTS_BY_CODE, UNKNOWN_TARGET


def read_log(log: str) -> dict | None:
    """The parsed log, or None if it cannot be read or names no known event or sensor."""
    work = {"log": log}
    if step_log_format(work) or is_unknown_input(work):
        return None
    return work


def code_lookup(log: str) -> str:
    work = read_log(log)
    if work is None or not work["parsed"].codes:
        return UNKNOWN_TARGET
    values = work["parsed"].fields
    events = [EVENTS_BY_CODE[code] for code in work["parsed"].codes]
    if any(field.name not in values for event in events for field in event.fields):
        return VALUES_OK.templates[0] if events == [SYS_OK] else UNKNOWN_TARGET
    return render_target(events, [0] * len(events), values)


def full_rules(log: str) -> str:
    work = read_log(log)
    if work is None or step_values(work):
        return UNKNOWN_TARGET
    events = work["orders"][0]
    return render_target(events, [0] * len(events), work["parsed"].fields)
