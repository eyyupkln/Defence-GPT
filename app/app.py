"""Defence-GPT web app: paste raw telemetry log lines and get Turkish explanations.

Every line is normalised as in training (src/normalize.py) and explained by the language model on the CPU, one
token at a time. Each result shows the level of the events that the explanation names, the tokens that the model
read and wrote, and warnings: when the explanation contains a number that the log does not contain, when a line is
too long, when it is not written like the training data and when none of its names was seen in training, so that
the user knows when not to trust an explanation.

Run: python -m app.app                               (model from the Hugging Face Hub)
     python -m app.app --checkpoint-dir checkpoints  (a model trained on this computer)
"""

import argparse
import html
import time
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download

from src.augment import EVENT_NAMES, FIELD_NAMES
from src.checks import numbers_not_in_log
from src.dataset import encode_prompt
from src.evaluate import described_events, load_model
from src.events import (CRITICAL, EVENTS, EVENTS_BY_CODE, INFO, SEVERITY_RANK, UNKNOWN_CODE, UNKNOWN_TARGET,
                        WARNING)
from src.generate_data import KNOWN_NAMES
from src.model import TelemetryGPT
from src.normalize import fold, normalize_log, parse_log
from src.tokenizer import END, SPECIAL_TOKENS, BPETokenizer

MODEL_REPO = "eyyupkln/defence-gpt"  # model repository on the Hugging Face Hub
MAX_LINES = 50  # lines explained per request
MAX_SHOWN = 300  # characters of a log line shown in its result
MAX_TOKENS_SHOWN = 200  # tokens of a line shown in its result
# names the model saw in training: the generator's codes and sensors and the randomiser's other names
TRAINED_NAMES = {fold(name) for name in chain(KNOWN_NAMES, *FIELD_NAMES.values(), *EVENT_NAMES.values())}
LEVELS = {CRITICAL: "Critical", WARNING: "Warning", INFO: "Info"}  # English names of the event levels

EXAMPLES = [  # (label, log lines) in the three syntaxes of the training data
    ("Critical battery", "[BAT_CRIT] BAT_VOLT=9.2V | ADDR:0x1A2B3C | TS:14:45:22"),
    ("Few satellites, no event code", "GPS_SAT: 2, ALT: 140 m; ts: 14:45:22"),
    ("High vibration in JSON", '{"event": "VIBE_HIGH", "VIBE": 45.2, "RPM": 5400}'),
    ("Two events", "[BAT_LOW|TEMP_HIGH] BAT_VOLT=10.4V TEMP_CPU=86.1°C | TS:09:12:30"),
    ("Two faults found from the values", "RPM=6100 BAT_VOLT=10.3V VIBE=72.5m/s/s | TS:03:31:35"),
    ("Event without a value", "[GPS_LOST] | TS:14:45:22"),
    ("Healthy status", "[SYS_OK] BAT_VOLT=12.4V ALT=150m GPS_SAT=14 | TS:14:45:22"),
    ("Three lines at once", "[TEMP_HIGH] TEMP_CPU=88.4°C\nSPEED: 31.5 m/s\nBAT_VOLT=11.9V ALT=150m GPS_SAT=11"),
]
NEW_LAYOUT_EXAMPLES = [  # (label, log line) in layouts of src/unseen_formats.py, which training never shows
    ("CSV row, no event code", "14:45:22,GPS_SAT,3,ALT,120"),
    ("Words and spaces", "14:45:22 TEMP_HIGH TEMP_CPU 88.4 °C ALT 150 m"),
    ("Arrows, no event code", "RSSI -> -112dBm / ALT -> 150m"),
    ("Syslog", "Dec 04 14:45:22 uav0 GPS_WEAK: HDOP is 4.2, GPS_SAT is 9"),
    ("Plain sentence", "battery voltage is 10.3 V; altitude is 140 m"),
]
WARNING_EXAMPLES = [  # (label, log line) that show a warning or an unknown line
    ("Number not in the log", "time=14:45:22 level=info BAT_VOLT=11.652V GPS_SAT=9"),
    ("Names not seen in training", "[ATT_WARN] ROLL=-18.45 | TS:14:45:22"),
    ("Unknown sensor", "fuel lvl at 45 %"),
]

EMPTY = '<p class="dg-empty">Paste log lines and press Explain, or click an example.</p>'
ABOUT = """\
**A language model, not a rule table.** Defence-GPT is a decoder-only Transformer, the same kind of model as GPT
but much smaller, trained from scratch for this project. Nobody wrote rules or limits into it: it learned to explain
logs from 44,126 synthetic training examples, each a log line followed by its Turkish explanation. The app's own code
only prepares a line (the same normalisation as in training) and checks the explanation afterwards.

**How it answers.** The tokenizer splits the line into tokens; open the token line under a result to see them. The
model reads `<LOG> line <SEP>` and writes the explanation one token at a time, always the most probable next token
(greedy decoding), until it writes `<END>`. Every digit is a token of its own, so numbers are copied digit by digit.

- **Architecture:** {layers} Transformer layers, {heads} attention heads, {dim}-dimensional token vectors
- **Parameters:** {params:,}
- **Tokenizer:** own byte-pair encoding (BPE) with {vocab:,} tokens
- **Context:** {block_size} tokens, log and explanation together
- **Training:** 15 epochs, 13.5 minutes on a laptop GPU; each epoch rewrites about 60% of the logs in new layouts

It learned the {faults} faults and warnings of the training data ({codes}) and a healthy status. Other sensors and
messages should get `TANIMSIZ KAYIT` (unknown record).

**Why a model and not rules.** A rule-based program with the limits of the data generator explains every test line
correctly, because the same limits made the data. But it can only read the formats it was written for:

| Exact match | Model | Rules |
|---|---|---|
| Test split in the training formats (5,268 lines) | 99.49% | 100% |
| 8 layouts never seen in training (mean, 200 lines each) | 84.0% | 0% |
| External test, new formats (46 lines with known events) | 56.5% | 0% |
| External test, ArduPilot messages (13 lines with known events) | 53.8% | 0% |

These are the results of the published model (report, sections 6 and 7). On layouts it has never seen, the model
is wrong more often, so every explanation is checked."""
WARNINGS_HELP = """\
- **Number not in the log**: the explanation contains a number that the log does not contain. Time stamps, dates
  and hex addresses do not count as values. Do not trust such an explanation.
- **Unfamiliar log format**: the line is not written like the training data (`[CODE] NAME=value | TS:...`,
  `CODE; NAME: value; ts: ...` or JSON). This also happens when a line mixes two of these syntaxes or uses an event
  code that the model was not trained on, such as `GPS_LOSS` for `GPS_LOST`. The model is wrong more often here.
- **Names not seen in training**: the line is written like the training data, but none of its event codes and
  sensor names was in the training data. The model is wrong more often here.
- **Line too long** or **explanation cut off**: the model reads at most {block_size} tokens, log and explanation
  together.

The level (Critical, Warning, Info) is the level of the events that the explanation names. **Unknown** means that
the model answered `TANIMSIZ KAYIT` (unknown record)."""
FOOTER = "Defence-GPT is a reading aid, not a safety system: the raw log stays the reference."

# system fonts, so that nothing is loaded from Google Fonts
THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate", font=["ui-sans-serif", "system-ui", "sans-serif"],
                       font_mono=["ui-monospace", "Consolas", "monospace"])
CSS = """
.dg-summary {display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 12px; font-size: 15px;}
.dg-pill {padding: 1px 10px; border-radius: 999px; font-size: 13px; font-weight: 600; color: #fff;
          background: var(--dg-color);}
.dg-tocheck {color: inherit; background: rgba(180, 83, 9, 0.15); border: 1px solid #b45309;}
.dg-card {margin-bottom: 10px; padding: 10px 14px; border: 1px solid var(--border-color-primary);
          border-left: 6px solid var(--dg-color); border-radius: 8px; background: var(--block-background-fill);}
.dg-critical {--dg-color: #b91c1c;}
.dg-warning {--dg-color: #b45309;}
.dg-info {--dg-color: #1d4ed8;}
.dg-unknown, .dg-none {--dg-color: #4b5563;}
.dg-head {display: flex; align-items: center; gap: 8px; min-height: 22px;}
.dg-badge {padding: 1px 8px; border-radius: 4px; font-size: 12px; font-weight: 700; letter-spacing: 0.04em;
           color: #fff; background: var(--dg-color);}
.dg-input textarea {font-family: var(--font-mono); font-size: 14px;}
.dg-codes {font-family: var(--font-mono); font-size: 13px; color: var(--body-text-color-subdued);}
.dg-log {margin-top: 6px; padding: 6px 8px; border-radius: 4px; font-family: var(--font-mono); font-size: 13px;
         overflow-wrap: anywhere; background: var(--background-fill-secondary);}
.dg-text {margin-top: 8px; font-size: 16px; line-height: 1.5;}
.dg-check {margin-top: 8px; padding: 6px 10px; border-left: 3px solid #b45309; border-radius: 4px; font-size: 14px;
           background: rgba(180, 83, 9, 0.12);}
.dg-tokens {margin-top: 8px; font-size: 13px; color: var(--body-text-color-subdued);}
.dg-tokens summary {width: fit-content; cursor: pointer;}
.dg-toklist {display: flex; flex-wrap: wrap; align-items: center; gap: 3px; margin-top: 6px;}
.dg-toklist b {min-width: 32px; font-weight: 600;}
.dg-tok {padding: 0 4px; border: 1px solid var(--border-color-primary); border-radius: 3px; white-space: pre;
         font-family: var(--font-mono); font-size: 12px; color: var(--body-text-color);
         background: var(--background-fill-secondary);}
.dg-special {color: #fff; border-color: #1d4ed8; background: #1d4ed8;}
.dg-digit {border-color: #1d4ed8; background: rgba(29, 78, 216, 0.15);}
.dg-empty {padding: 24px 0; color: var(--body-text-color-subdued);}
"""


@dataclass
class Result:
    """One explained log line."""
    line: str
    text: str = ""  # the explanation; empty if the model did not run
    warnings: list[str] = field(default_factory=list)
    read: list[str] = field(default_factory=list)  # the tokens that the model read: <LOG> line <SEP>
    written: list[str] = field(default_factory=list)  # the tokens that the model wrote
    seconds: float = 0.0  # time of the generation


def download_model(repo: str) -> Path:
    """Download the weights and the tokenizer on the first start; later starts use the cache."""
    paths = [hf_hub_download(repo_id=repo, filename=name) for name in ("model.pt", "tokenizer.json")]
    return Path(paths[0]).parent


def explain(model: TelemetryGPT, tokenizer: BPETokenizer, line: str) -> Result:
    """The explanation of one log line, the tokens behind it and the warnings about it."""
    log = normalize_log(line)
    prompt = encode_prompt(tokenizer, log)
    result = Result(line, read=[tokenizer.tokens[i] for i in prompt])
    if len(prompt) >= model.block_size:
        result.warnings.append(f"Line too long: the model reads at most {model.block_size} tokens.")
        return result
    start = time.perf_counter()
    output_ids = model.generate(torch.tensor([prompt]))[0]
    result.seconds = time.perf_counter() - start
    result.text = tokenizer.decode(output_ids)
    result.written = [tokenizer.tokens[i] for i in output_ids]
    if len(prompt) + len(output_ids) >= model.block_size:  # stopped by the limit, not by <END>
        result.warnings.append("Explanation cut off: the line is too long.")
    else:
        result.written.append(tokenizer.tokens[END])
    invented = numbers_not_in_log(line, result.text)
    if invented:
        result.warnings.append(f"Number not in the log: {', '.join(invented)}. Do not trust this explanation.")
    if UNKNOWN_TARGET not in result.text:  # an unknown line needs no warning about its format or names
        parsed = parse_log(log)
        if parsed is None:  # not one of the generator's three syntaxes
            result.warnings.append("Unfamiliar log format: the model is wrong more often here.")
        elif not any(fold(name) in TRAINED_NAMES for name in [*parsed.codes, *parsed.fields]):
            result.warnings.append("Names not seen in training: the model is wrong more often here.")
    return result


def level_of(text: str) -> tuple[str, list[str]]:
    """The level of an explanation and the events it names; level "" if it names no known event."""
    codes = described_events(text)
    if codes == [UNKNOWN_CODE]:
        return "Unknown", []
    if not codes:
        return "", []
    return LEVELS[min((EVENTS_BY_CODE[code].severity for code in codes), key=SEVERITY_RANK.get)], codes


def chips(tokens: list[str]) -> str:
    """Tokens as small boxes: special tokens blue, digits tinted, a space inside a token shown as a dot."""
    boxes = []
    for token in tokens[:MAX_TOKENS_SHOWN]:
        kind = " dg-special" if token in SPECIAL_TOKENS else " dg-digit" if token.isdecimal() else ""
        boxes.append(f'<span class="dg-tok{kind}">{html.escape(token.replace(" ", "·"))}</span>')
    if len(tokens) > MAX_TOKENS_SHOWN:
        boxes.append(f"<span>... {len(tokens) - MAX_TOKENS_SHOWN} more</span>")
    return "".join(boxes)


def token_view(result: Result) -> str:
    """The tokens that the model read and wrote, folded under a result."""
    rows = "".join(f'<div class="dg-toklist"><b>{name}</b>{chips(tokens)}</div>'
                   for name, tokens in (("In", result.read), ("Out", result.written)) if tokens)
    return (f'<details class="dg-tokens"><summary>{len(result.read)} tokens in, {len(result.written)} tokens out, '
            f'{result.seconds:.2f} s</summary>{rows}</details>')


def render(results: list[Result], total: int) -> str:
    """The results as HTML: a summary and one card per line. Every text from the user or the model is escaped."""
    if not results:
        return EMPTY
    counts, to_check, cards = dict.fromkeys(["Critical", "Warning", "Info", "Unknown"], 0), 0, []
    for result in results:
        level, codes = level_of(result.text)
        if level:
            counts[level] += 1
        to_check += bool(result.warnings)
        line = result.line if len(result.line) <= MAX_SHOWN else result.line[:MAX_SHOWN] + " ..."
        # upper case in Python: CSS text-transform would write "CRİTİCAL" on a Turkish browser
        head = (f'<div class="dg-head"><span class="dg-badge">{level.upper()}</span>'
                f'<span class="dg-codes">{" ".join(codes)}</span></div>') if level else ""
        checks = "".join(f'<div class="dg-check">⚠ {html.escape(warning)}</div>' for warning in result.warnings)
        cards.append(f'<div class="dg-card dg-{level.lower() or "none"}">{head}'
                     f'<div class="dg-log">{html.escape(line)}</div>'
                     f'<div class="dg-text">{html.escape(result.text) or "No explanation."}</div>'
                     f'{checks}{token_view(result)}</div>')
    seconds = sum(result.seconds for result in results)
    summary = f"{len(results)} line{'s' if len(results) > 1 else ''} explained in {seconds:.1f} s"
    if total > len(results):
        summary += f" (only the first {MAX_LINES} of {total})"
    pills = [f'<span class="dg-pill dg-{level.lower()}">{level} {n}</span>' for level, n in counts.items() if n]
    if to_check:
        pills.append(f'<span class="dg-pill dg-tocheck">⚠ {to_check} to check</span>')
    return f'<div class="dg-summary"><span>{summary}</span>{"".join(pills)}</div>{"".join(cards)}'


def about(model: TelemetryGPT, tokenizer: BPETokenizer, params: int) -> str:
    """The "About the model" text with the numbers of the loaded model."""
    faults = [event.code for event in EVENTS if event.severity != INFO]
    return ABOUT.format(layers=len(model.blocks), heads=model.blocks[0].attention.num_heads,
                        dim=model.token_embedding.embedding_dim, params=params, vocab=len(tokenizer),
                        block_size=model.block_size, faults=len(faults), codes=", ".join(f"`{c}`" for c in faults))


def build_app(model: TelemetryGPT, tokenizer: BPETokenizer, source: str) -> gr.Blocks:
    def explain_all(text: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return render([explain(model, tokenizer, line) for line in lines[:MAX_LINES]], len(lines))

    params = sum(parameter.numel() for parameter in model.parameters())
    # analytics_enabled=False: Gradio sends no usage statistics and does not check for updates
    with gr.Blocks(title="Defence-GPT", analytics_enabled=False) as app:
        gr.Markdown(f"# Defence-GPT\nA small GPT-style language model that reads raw UAV telemetry log lines and "
                    f"writes a Turkish explanation for each, one token at a time. It has {params / 1e6:.1f} million "
                    f"parameters, was trained from scratch for this project and runs on the CPU. Every explanation "
                    f"is checked, and a warning shows when it should not be trusted.  \nModel: {source}")
        result = gr.HTML(EMPTY, render=False)  # created first so that the examples can fill it; shown on the right
        with gr.Row():
            with gr.Column(scale=2):
                logs = gr.Textbox(label=f"Log lines (one per line, up to {MAX_LINES})", lines=8,
                                  placeholder=EXAMPLES[0][1], elem_classes=["dg-input"])
                with gr.Row():
                    clear = gr.Button("Clear")
                    button = gr.Button("Explain", variant="primary")
                for label, examples in (("Examples in the formats of the training data", EXAMPLES),
                                        ("Examples in layouts never seen in training", NEW_LAYOUT_EXAMPLES),
                                        ("Examples of warnings and unknown lines", WARNING_EXAMPLES)):
                    # a click on an example also explains it
                    gr.Examples(examples=[lines for _, lines in examples],
                                example_labels=[name for name, _ in examples], inputs=logs, outputs=result,
                                fn=explain_all, run_on_click=True, cache_examples=False, label=label)
            with gr.Column(scale=3):
                result.render()
        with gr.Accordion("About the model", open=False):
            gr.Markdown(about(model, tokenizer, params))
        with gr.Accordion("What the warnings mean", open=False):
            gr.Markdown(WARNINGS_HELP.format(block_size=model.block_size))
        gr.Markdown(FOOTER)
        button.click(explain_all, inputs=logs, outputs=result)
        clear.click(lambda: ("", EMPTY), outputs=[logs, result])
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, help="use a local model instead of the Hub")
    parser.add_argument("--repo", default=MODEL_REPO, help="model repository on the Hugging Face Hub")
    parser.add_argument("--port", type=int, help="default: the first free port from 7860")
    args = parser.parse_args()

    model, tokenizer = load_model(args.checkpoint_dir or download_model(args.repo), "cpu")
    source = (f"local checkpoint `{args.checkpoint_dir}`" if args.checkpoint_dir
              else f"[{args.repo}](https://huggingface.co/{args.repo}) on the Hugging Face Hub")
    build_app(model, tokenizer, source).launch(server_port=args.port, theme=THEME, css=CSS)


if __name__ == "__main__":
    main()
