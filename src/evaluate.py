"""Evaluate the model and two rule-based systems on the test split.

Every event has four valid explanations, so an output is compared with all valid
references. Metrics (all 0-1):
  exact_match       the output is one of the valid references
  event_accuracy    the output describes exactly the right events
  value_accuracy    the output contains exactly the right numbers
  bleu, chrf        similarity to the references
  invented_numbers  the output has a number that is not a value in the log (lower is better)

Run: python -m src.evaluate
"""

import argparse
import re
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path

import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.chrf_score import sentence_chrf

from src import baseline
from src.data_io import read_jsonl, write_json, write_jsonl
from src.dataset import encode_prompt
from src.events import EVENTS, EVENTS_BY_CODE, SEVERITY_RANK, UNKNOWN_CODE, UNKNOWN_TARGET
from src.model import TelemetryGPT
from src.tokenizer import BPETokenizer

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# {FIELD} in a template becomes "any number"
EVENT_PATTERNS = {
    event.code: [re.compile(re.sub(r"\\\{\w+\\\}", lambda _: NUMBER.pattern, re.escape(t)))
                 for t in event.templates + event.no_value_templates]
    for event in EVENTS
}


def load_model(checkpoint_dir: Path, device: str) -> tuple[TelemetryGPT, BPETokenizer]:
    tokenizer = BPETokenizer.load(checkpoint_dir / "tokenizer.json")
    checkpoint = torch.load(checkpoint_dir / "model.pt", map_location=device, weights_only=True)
    model = TelemetryGPT(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), tokenizer


def translate_all(model: TelemetryGPT, tokenizer: BPETokenizer, logs: list[str], device: str,
                  batch_size: int = 128) -> list[str]:
    """Translate logs in batches; prompts of the same length go together, so no padding is needed."""
    prompts = [encode_prompt(tokenizer, log) for log in logs]
    by_length = defaultdict(list)
    for i, prompt in enumerate(prompts):
        by_length[len(prompt)].append(i)
    outputs = [""] * len(logs)
    for indices in by_length.values():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            ids = torch.tensor([prompts[i] for i in batch], device=device)
            for i, out in zip(batch, model.generate(ids)):
                outputs[i] = tokenizer.decode(out)
    return outputs


def references(record: dict) -> list[str]:
    """All valid explanations of a record."""
    if record["events"] == [UNKNOWN_CODE]:
        return [UNKNOWN_TARGET]
    orders = [record["events"]]
    if not record["tagged"]:
        # without a tag, two events of the same severity can come in either order
        orders = [order for order in permutations(record["events"])
                  if [SEVERITY_RANK[EVENTS_BY_CODE[c].severity] for c in order]
                  == sorted(SEVERITY_RANK[EVENTS_BY_CODE[c].severity] for c in order)]
    return [" ".join(t.format(**record["values"]) for t in templates)
            for order in orders
            for templates in product(*(EVENTS_BY_CODE[code].templates_for(record["values"]) for code in order))]


def described_events(output: str) -> list[str]:
    if output == UNKNOWN_TARGET:
        return [UNKNOWN_CODE]
    return sorted(code for code, patterns in EVENT_PATTERNS.items() if any(p.search(output) for p in patterns))


def score(record: dict, output: str) -> dict:
    refs = references(record)
    exact = output in refs
    log_values = {*record["values"].values(), *record["context"].values()}
    return {
        "exact_match": exact,
        "event_accuracy": described_events(output) == sorted(record["events"]),
        "value_accuracy": Counter(NUMBER.findall(output)) == Counter(record["values"].values()),
        "chrf": 1.0 if exact else max(sentence_chrf(ref, output) for ref in refs) if output else 0.0,
        "invented_numbers": any(number not in log_values for number in NUMBER.findall(output)),
    }


def summarize(records: list[dict], outputs: list[str], scores: list[dict]) -> dict:
    def mean(indices: list[int], metric: str) -> float:
        return round(sum(scores[i][metric] for i in indices) / len(indices), 4)

    everything = list(range(len(records)))
    result = {metric: mean(everything, metric) for metric in scores[0]}
    result["bleu"] = round(corpus_bleu([[ref.split() for ref in references(r)] for r in records],
                                       [out.split() for out in outputs],
                                       smoothing_function=SmoothingFunction().method1), 4)
    known = [r["events"] != [UNKNOWN_CODE] for r in records]
    groups = {
        "with event code": lambda i: known[i] and records[i]["tagged"],
        "without event code": lambda i: known[i] and not records[i]["tagged"],
        "one event": lambda i: known[i] and len(records[i]["events"]) == 1,
        "two events": lambda i: len(records[i]["events"]) == 2,
        "event without value": lambda i: known[i] and not all(
            EVENTS_BY_CODE[code].has_values(records[i]["values"]) for code in records[i]["events"]),
        "only normal values": lambda i: records[i]["events"] in (["SYS_OK"], ["VALUES_OK"]),
        "unknown input": lambda i: not known[i],
        **{f"{s} syntax": lambda i, s=s: known[i] and records[i]["syntax"] == s for s in ("bracket", "kv", "json")},
    }
    result["exact_match_by_group"] = {
        name: {"records": len(indices), "exact_match": mean(indices, "exact_match")}
        for name, test in groups.items() if (indices := [i for i in everything if test(i)])
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("results/test_metrics.json"))
    parser.add_argument("--errors", type=Path, default=Path("data/processed/test_errors.jsonl"))
    args = parser.parse_args()

    records = read_jsonl(args.data)
    logs = [record["log"] for record in records]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(args.checkpoint_dir, device)
    outputs = {
        "model": translate_all(model, tokenizer, logs, device),
        "code_lookup": [baseline.code_lookup(log) for log in logs],
        "full_rules": [baseline.full_rules(log) for log in logs],
    }

    result = {"records": len(records)}
    for name, texts in outputs.items():
        scores = [score(record, text) for record, text in zip(records, texts)]
        result[name] = summarize(records, texts, scores)
        print(name, {k: v for k, v in result[name].items() if k != "exact_match_by_group"})
        if name == "model":
            write_jsonl([{**record, "output": text, **s} for record, text, s in zip(records, texts, scores)
                         if not s["exact_match"]], args.errors)
    write_json(result, args.out)


if __name__ == "__main__":
    main()
