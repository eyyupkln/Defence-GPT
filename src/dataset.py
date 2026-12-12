"""Records as token ids: <LOG> log <SEP> target <END>."""

import random

import torch
from torch.utils.data import Dataset

from src.augment import restyle
from src.tokenizer import END, LOG, PAD, SEP, BPETokenizer

IGNORE = -100  # positions that do not count in the loss


def encode_prompt(tokenizer: BPETokenizer, log: str) -> list[int]:
    return [LOG] + tokenizer.encode(log) + [SEP]


def make_example(tokenizer: BPETokenizer, log: str, target: str, block_size: int):
    """(input ids, labels), or None if the record has more than block_size tokens."""
    prompt = encode_prompt(tokenizer, log)
    ids = prompt + tokenizer.encode(target) + [END]
    if len(ids) > block_size:
        return None
    # the model predicts the next token; only the explanation counts in the loss
    labels = [IGNORE] * (len(prompt) - 1) + ids[len(prompt):]
    return torch.tensor(ids[:-1]), torch.tensor(labels)


class LogDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer: BPETokenizer, block_size: int):
        self.records, self.tokenizer, self.block_size = records, tokenizer, block_size
        self.original = []
        for record in records:
            example = make_example(tokenizer, record["log"], record["target"], block_size)
            if example is None:
                raise ValueError(f"record {record['id']} has more than {block_size} tokens")
            self.original.append(example)
        self.examples = list(self.original)

    def restyle(self, rng: random.Random) -> int:
        """Write every log in a random format (augment.py) for the next epoch.
        A log that becomes too long keeps its own format; returns how many did."""
        too_long = 0
        for i, record in enumerate(self.records):
            example = make_example(self.tokenizer, restyle(record, rng), record["target"], self.block_size)
            if example is None:
                example, too_long = self.original[i], too_long + 1
            self.examples[i] = example
        return too_long

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.examples[index]


def collate(batch: list[tuple]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad the examples of a batch to the same length."""
    inputs, labels = zip(*batch)
    return (
        torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=PAD),
        torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE),
    )
