"""Read and write datasets as JSON Lines (one JSON object per line, UTF-8)."""

import json
import unicodedata
from pathlib import Path


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write records to `path`, creating its folder if needed.

    ensure_ascii=False keeps Turkish characters readable in the file ("ş", not "\\u015f").
    newline="\\n" writes the same bytes on Windows and Linux, so a file generated
    with the same seed is byte-for-byte identical on every machine.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    """Read all records from a JSON Lines file."""
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def visible(text: str) -> str:
    """Show invisible differences when printing examples: tabs as \\t, combining marks as <U+XXXX>."""
    return "".join("\\t" if c == "\t" else f"<U+{ord(c):04X}>" if unicodedata.combining(c) else c for c in text)
