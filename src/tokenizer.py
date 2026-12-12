"""BPE tokenizer trained on the training split.

Digits are never merged, so the model copies numbers digit by digit. Spaces are
part of the tokens, so decode(encode(text)) gives the same text back. Each log is
also seen in two random formats (augment.py), as in training.

Run: python -m src.tokenizer
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from src.augment import restyle
from src.data_io import read_jsonl, write_json

PAD, UNK, LOG, SEP, END = range(5)
SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<LOG>", "<SEP>", "<END>"]

# one digit | a word with its leading space | punctuation with its leading space | a space
PIECE = re.compile(r"\d| ?[^\W\d]+| ?[^\w\s]+|\s")


def merge(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Join every occurrence of `pair`: (B, A, T), (B, A) -> (BA, T)."""
    out, i = [], 0
    while i < len(symbols):
        if symbols[i:i + 2] == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, tokens: list[str], merges: list[tuple[str, str]]):
        self.tokens = tokens
        self.merges = merges
        self.id_of = {token: i for i, token in enumerate(tokens)}
        self.rank = {pair: i for i, pair in enumerate(merges)}
        self.cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.tokens)

    @classmethod
    def train(cls, texts: list[str], vocab_size: int, min_frequency: int) -> "BPETokenizer":
        pieces = Counter(piece for text in texts for piece in PIECE.findall(text))
        words = {tuple(piece): count for piece, count in pieces.items()}
        tokens = SPECIAL_TOKENS + sorted({char for word in words for char in word})
        merges = []
        while len(tokens) < vocab_size:
            pairs = Counter()
            for word, count in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += count
            if not pairs:
                break
            best = max(pairs, key=lambda pair: (pairs[pair], pair))  # ties broken alphabetically
            if pairs[best] < min_frequency:
                break
            words = {merge(word, best): count for word, count in words.items()}
            merges.append(best)
            if "".join(best) not in tokens:
                tokens.append("".join(best))
        return cls(tokens, merges)

    def _encode_piece(self, piece: str) -> list[int]:
        symbols = tuple(piece)
        while len(symbols) > 1:
            # apply the merge that was learned first
            best = min(zip(symbols, symbols[1:]), key=lambda pair: self.rank.get(pair, len(self.rank)))
            if best not in self.rank:
                break
            symbols = merge(symbols, best)
        return [self.id_of.get(symbol, UNK) for symbol in symbols]

    def encode(self, text: str) -> list[int]:
        ids = []
        for piece in PIECE.findall(text):
            if piece not in self.cache:
                self.cache[piece] = self._encode_piece(piece)
            ids += self.cache[piece]
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tokens[i] for i in ids if i >= len(SPECIAL_TOKENS))

    def save(self, path: Path) -> None:
        write_json({"tokens": self.tokens, "merges": self.merges}, path)

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["tokens"], [tuple(pair) for pair in data["merges"]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=4000, help="upper limit")
    parser.add_argument("--min-frequency", type=int, default=100, help="stop when no pair is this frequent")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = read_jsonl(args.train)
    rng = random.Random(f"tokenizer-{args.seed}")
    texts = [text for record in records
             for text in (record["log"], restyle(record, rng), restyle(record, rng), record["target"])]
    tokenizer = BPETokenizer.train(texts, args.vocab_size, args.min_frequency)
    tokenizer.save(args.out)

    lengths = sorted(len(tokenizer.encode(r["log"])) + len(tokenizer.encode(r["target"])) + 3 for r in records)
    print(f"vocabulary: {len(tokenizer)} tokens")
    print(f"tokens per record: mean {sum(lengths) / len(lengths):.1f}, max {lengths[-1]}")


if __name__ == "__main__":
    main()
