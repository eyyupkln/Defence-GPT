"""Defence-GPT on your own computer: paste log lines and read their Turkish explanations.

Run: python -m app.app                               (the published model, downloaded on the first start)
     python -m app.app --checkpoint-dir checkpoints  (a model trained on this computer)
"""

import argparse
import html
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download

from src.checks import level_of, warnings_for
from src.dataset import encode_prompt
from src.evaluate import load_model
from src.model import TelemetryGPT
from src.normalize import normalize_log
from src.tokenizer import BPETokenizer

MODEL_REPO = "eyyupkln/defence-gpt"  # on the Hugging Face Hub
MAX_LINES = 50  # lines explained per click
LEVELS = ("Critical", "Warning", "Info", "Unknown", "No explanation")

EXAMPLES = {
    "A short flight": """\
[SYS_OK] BAT_VOLT=12.4V ALT=150m GPS_SAT=14 | TS:14:02:10
[WIND_HIGH] WIND=13.6m/s ALT=148m | TS:14:21:35
{"event": "GPS_LOST", "GPS_SAT": 3, "ts": "14:29:02"}
BAT_LOW; BAT_VOLT: 10.3 V; ts: 14:31:47
[BAT_CRIT] BAT_VOLT=9.2V | TS:14:33:20""",
    "Two faults, no event code": "RPM=6100 BAT_VOLT=10.3V VIBE=72.5m/s/s",
    "A layout never seen in training": "battery voltage is 10.3 V; altitude is 140 m",
    "An unknown sensor": "fuel lvl at 45 %",
    "A wrong explanation": "time=14:45:22 level=info BAT_VOLT=11.652V GPS_SAT=9",
}

INTRO = """\
# Defence-GPT
A small GPT, trained from scratch, that explains raw UAV telemetry logs in Turkish. It runs on this computer."""
EMPTY = '<p class="dg-soft">Paste log lines and press Explain, or choose an example.</p>'
FOOTER = "Defence-GPT is a reading aid, not a safety system: the raw log stays the reference."

# system fonts, so that nothing is loaded from Google Fonts
THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate", font=["Segoe UI", "system-ui", "sans-serif"],
                       font_mono=["ui-monospace", "Consolas", "monospace"])
CSS = """
.dg-critical {--level: #b8202a;}
.dg-warning {--level: #8a5a00;}
.dg-info {--level: #1a5fb4;}
.dg-unknown, .dg-none {--level: #52616f;}
.dg-card {margin-top: 10px; padding: 10px 14px; border: 1px solid var(--border-color-primary);
          border-left: 5px solid var(--level); border-radius: 6px; background: var(--block-background-fill);}
.dg-badge {margin-right: 8px; padding: 1px 8px; border-radius: 3px; font-size: 13px; font-weight: 600; color: #fff;
           background: var(--level);}
.dg-log, .dg-lines textarea {font-family: var(--font-mono); font-size: 13px;}
.dg-log {margin-top: 6px; overflow-wrap: anywhere; opacity: 0.8;}
.dg-text {margin-top: 6px; font-size: 16px; line-height: 1.5;}
.dg-check {margin-top: 8px; padding: 6px 10px; border-left: 3px solid #8a5a00; font-size: 14px;
           background: rgba(200, 140, 0, 0.15);}
.dg-soft {opacity: 0.75;}
"""


@dataclass
class Result:
    line: str
    text: str = ""  # the explanation; empty if the line is too long
    warnings: list[str] = field(default_factory=list)


def download_model(repo: str) -> Path:
    """Download the weights and the tokenizer on the first start; later starts use the cache."""
    paths = [hf_hub_download(repo_id=repo, filename=name) for name in ("model.pt", "tokenizer.json")]
    return Path(paths[0]).parent


def explain(model: TelemetryGPT, tokenizer: BPETokenizer, line: str) -> Result:
    prompt = encode_prompt(tokenizer, normalize_log(line))
    if len(prompt) >= model.block_size:
        return Result(line, warnings=[f"Line too long: the model reads at most {model.block_size} tokens, "
                                      f"and this line has {len(prompt)}."])
    output = model.generate(torch.tensor([prompt]))[0]
    text = tokenizer.decode(output)
    warnings = warnings_for(line, text)
    if len(prompt) + len(output) >= model.block_size:  # stopped by the limit, not by <END>
        warnings.insert(0, "Explanation cut off: the line is too long.")
    return Result(line, text, warnings)


def render(results: list[Result]) -> str:
    """One card per line. Text from the user and from the model is escaped."""
    cards = []
    for result in results:
        level, codes = level_of(result.text)
        warnings = "".join(f'<div class="dg-check">{html.escape(warning)}</div>' for warning in result.warnings)
        cards.append(f'<div class="dg-card dg-{level.lower() or "none"}">'
                     f'<span class="dg-badge">{level or "No explanation"}</span>{" ".join(codes)}'
                     f'<div class="dg-log">{html.escape(result.line)}</div>'
                     f'<div class="dg-text">{html.escape(result.text)}</div>{warnings}</div>')
    return "".join(cards)


def build_app(model: TelemetryGPT, tokenizer: BPETokenizer) -> gr.Blocks:
    def explain_all(text: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return EMPTY
        start = time.perf_counter()
        results = [explain(model, tokenizer, line) for line in lines[:MAX_LINES]]
        seconds = time.perf_counter() - start
        counts = Counter(level_of(result.text)[0] or "No explanation" for result in results)
        summary = ", ".join(f"{counts[level]} {level}" for level in LEVELS if counts[level]) + f" in {seconds:.1f} s"
        if len(lines) > MAX_LINES:
            summary += f" (the first {MAX_LINES} of {len(lines)} lines)"
        return f'<p class="dg-soft">{summary}</p>{render(results)}'

    # analytics_enabled=False: Gradio sends no usage statistics and does not check for updates
    with gr.Blocks(title="Defence-GPT", analytics_enabled=False) as app:
        gr.Markdown(INTRO)
        output = gr.HTML(EMPTY, render=False)  # created first, so that the examples can fill it
        with gr.Row():
            with gr.Column(scale=2):
                logs = gr.Textbox(label="Log lines, one per line", lines=8, elem_classes=["dg-lines"])
                with gr.Row():
                    clear = gr.Button("Clear")
                    button = gr.Button("Explain", variant="primary")
                gr.Examples(list(EXAMPLES.values()), inputs=logs, outputs=output, fn=explain_all, run_on_click=True,
                            cache_examples=False, example_labels=list(EXAMPLES))
            with gr.Column(scale=3):
                output.render()
        gr.Markdown(FOOTER)
        button.click(explain_all, inputs=logs, outputs=output)
        clear.click(lambda: ("", EMPTY), outputs=[logs, output])
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, help="use a local model instead of the published one")
    parser.add_argument("--port", type=int, help="default: the first free port from 7860")
    args = parser.parse_args()

    model, tokenizer = load_model(args.checkpoint_dir or download_model(MODEL_REPO), "cpu")
    build_app(model, tokenizer).launch(server_port=args.port, theme=THEME, css=CSS)


if __name__ == "__main__":
    main()
