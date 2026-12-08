"""Decoder-only Transformer (GPT-style)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import IGNORE
from src.tokenizer import END


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.attention = nn.MultiheadAttention(embedding_dim, num_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        # Pre-LN: normalise before each sub-layer, then add the residual
        h = self.ln1(x)
        h, _ = self.attention(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + h
        return x + self.mlp(self.ln2(x))


class TelemetryGPT(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, num_heads: int, num_layers: int,
                 block_size: int, dropout: float):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(TransformerBlock(embedding_dim, num_heads, dropout) for _ in range(num_layers))
        self.ln_final = nn.LayerNorm(embedding_dim)
        self.output = nn.Linear(embedding_dim, vocab_size)
        # True = this position may not be seen (the future)
        mask = torch.triu(torch.ones(block_size, block_size, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids: torch.Tensor, labels: torch.Tensor | None = None):
        length = ids.size(1)
        x = self.token_embedding(ids) + self.position_embedding(torch.arange(length, device=ids.device))
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, self.causal_mask[:length, :length])
        logits = self.output(self.ln_final(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE)
        return logits, loss

    @torch.no_grad()
    def generate(self, prompts: torch.Tensor) -> list[list[int]]:
        """Greedy decoding for a batch of prompts of the same length."""
        ids = prompts
        finished = torch.zeros(len(ids), dtype=torch.bool, device=ids.device)
        while ids.size(1) < self.block_size and not finished.all():
            logits, _ = self(ids)
            next_ids = logits[:, -1].argmax(dim=-1)
            next_ids[finished] = END
            finished |= next_ids == END
            ids = torch.cat([ids, next_ids[:, None]], dim=1)
        outputs = ids[:, prompts.size(1):].tolist()
        return [out[:out.index(END)] if END in out else out for out in outputs]
