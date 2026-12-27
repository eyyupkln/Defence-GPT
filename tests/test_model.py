"""The Transformer and its training examples."""

import torch

from src.dataset import IGNORE, collate, encode_prompt, make_example
from src.evaluate import translate_all
from src.generate_data import generate_dataset
from src.model import TelemetryGPT
from src.tokenizer import END, BPETokenizer

RECORDS = generate_dataset(1000, seed=1)
TOKENIZER = BPETokenizer.train([text for r in RECORDS for text in (r["log"], r["target"])],
                               vocab_size=600, min_frequency=10)


def small_model() -> TelemetryGPT:
    torch.manual_seed(0)
    return TelemetryGPT(len(TOKENIZER), embedding_dim=64, num_heads=2, num_layers=2, block_size=128, dropout=0.0)


def test_no_position_sees_the_future():
    model, ids = small_model(), torch.randint(5, 200, (1, 40))
    changed = ids.clone()
    changed[0, 25:] = 7
    before, after = model(ids)[0], model(changed)[0]
    assert torch.allclose(before[0, :25], after[0, :25], atol=1e-5)
    assert not torch.allclose(before[0, 25:], after[0, 25:], atol=1e-5)


def test_only_the_explanation_counts_in_the_loss():
    log, target = RECORDS[0]["log"], RECORDS[0]["target"]
    _, labels = make_example(TOKENIZER, log, target, block_size=512)
    prompt = len(encode_prompt(TOKENIZER, log))
    assert set(labels[:prompt - 1].tolist()) == {IGNORE}
    assert labels[prompt - 1:].tolist() == TOKENIZER.encode(target) + [END]


def test_model_learns_a_few_logs_by_heart():
    model = small_model()
    few = [r for r in RECORDS if make_example(TOKENIZER, r["log"], r["target"], model.block_size)][:6]
    ids, labels = collate([make_example(TOKENIZER, r["log"], r["target"], model.block_size) for r in few])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(100):
        loss = model(ids, labels)[1]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert translate_all(model, TOKENIZER, [r["log"] for r in few], "cpu") == [r["target"] for r in few]
