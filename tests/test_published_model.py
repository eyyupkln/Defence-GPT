"""The published model in the README, the app and the web page. Its weights are in docs/model/."""

import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from app.app import EXAMPLES, Result, explain, render
from src.checks import level_of
from src.export_web import names_and_sentences
from src.model import TelemetryGPT
from src.tokenizer import BPETokenizer

ROOT = Path(__file__).parents[1]
PAGE = json.loads((ROOT / "docs/model/model.json").read_text(encoding="utf-8"))
WEIGHTS = torch.from_file(str(ROOT / "docs/model/weights.bin"), size=PAGE["parameters"], dtype=torch.float32)
TOKENIZER = BPETokenizer(PAGE["tokens"], [tuple(pair) for pair in PAGE["merges"]])
MODEL = TelemetryGPT(**PAGE["config"]).eval()
torch.nn.utils.vector_to_parameters(WEIGHTS, MODEL.parameters())


def test_model_writes_the_examples_of_the_readme():
    section = (ROOT / "README.md").read_text(encoding="utf-8").split("## Examples")[1].split("\n## ")[0]
    examples = re.findall(r"^\| `(.+?)`.*? \| (.+?) \| .+ \|$", section, re.MULTILINE)
    assert len(examples) == 3
    for log, explanation in examples:
        assert explain(MODEL, TOKENIZER, log.replace("\\|", "|")).text == explanation


def test_doubtful_explanations_get_a_warning():
    for line, warnings in (
        ("[BAT_CRIT] BAT_VOLT=9.2V | TS:14:45:22", []),
        ("battery voltage is 10.3 V; altitude is 140 m", ["Unfamiliar log format"]),
        ("[ATT_WARN] ROLL=-18.45 | TS:14:45:22", ["Names not seen in training"]),
        ("time=14:45:22 level=info BAT_VOLT=11.652V GPS_SAT=9", ["Number not in the log", "Unfamiliar log format"]),
        ("[BAT_CRIT] BAT_VOLT=9.2V " * 50, ["Line too long"]),
    ):
        assert [warning.split(":")[0] for warning in explain(MODEL, TOKENIZER, line).warnings] == warnings


def test_app_shows_text_from_outside_as_text():
    page = render([Result("<script>alert(1)</script>", "<b>x</b>", ["<i>y</i>"])])
    assert not any(tag in page for tag in ("<script>", "<b>", "<i>"))


def test_page_has_the_current_events_and_names():
    assert PAGE == {**PAGE, **names_and_sentences()}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_page_gives_the_same_answers_as_python():
    lines = "\n".join(EXAMPLES.values()).splitlines()
    with (ROOT / "data/external/new_format_logs.csv").open(encoding="utf-8", newline="") as file:
        lines += [row["log"] for row in csv.DictReader(file)][::5]
    page = subprocess.run(["node", ROOT / "tests/page.js"], input=json.dumps(lines), capture_output=True,
                          encoding="utf-8", check=True)
    for line, answer in zip(lines, json.loads(page.stdout), strict=True):
        result = explain(MODEL, TOKENIZER, line)
        assert answer == [result.text, level_of(result.text)[0], result.warnings]
