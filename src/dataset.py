"""Records as token ids: <LOG> log <SEP> target <END>."""

import torch
from torch.utils.data import Dataset

from src.tokenizer import END, LOG, PAD, SEP, BPETokenizer

IGNORE = -100  # positions that do not count in the loss


def encode_prompt(tokenizer: BPETokenizer, log: str) -> list[int]:
    return [LOG] + tokenizer.encode(log) + [SEP]


class LogDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer: BPETokenizer, block_size: int):
        self.examples = []
        for record in records:
            prompt = encode_prompt(tokenizer, record["log"])
            ids = prompt + tokenizer.encode(record["target"]) + [END]
            if len(ids) > block_size:
                raise ValueError(f"record {record['id']} has {len(ids)} tokens, more than {block_size}")
            # the model predicts the next token; only the explanation counts in the loss
            labels = [IGNORE] * (len(prompt) - 1) + ids[len(prompt):]
            self.examples.append((torch.tensor(ids[:-1]), torch.tensor(labels)))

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
