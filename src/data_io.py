"""Read and write JSON Lines and JSON files (UTF-8)."""

import json
import unicodedata
from pathlib import Path


def write_jsonl(records: list[dict], path: Path) -> None:
    # newline="\n" gives the same bytes on Windows and Linux
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(data: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def visible(text: str) -> str:
    """Show tabs as \\t and combining marks as <U+XXXX> when printing examples."""
    return "".join("\\t" if c == "\t" else f"<U+{ord(c):04X}>" if unicodedata.combining(c) else c for c in text)
