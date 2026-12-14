"""Train the model on the training split and keep the epoch with the lowest validation loss.

Every epoch writes the training logs in new random formats (augment.py); the
validation logs keep their own formats.

Run: python -m src.train
"""

import argparse
import random
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.data_io import read_jsonl, write_json
from src.dataset import IGNORE, LogDataset, collate
from src.model import TelemetryGPT
from src.tokenizer import BPETokenizer

MODEL_KEYS = ("embedding_dim", "num_heads", "num_layers", "block_size", "dropout")


@torch.no_grad()
def validation_loss(model: TelemetryGPT, loader: DataLoader, device: str) -> float:
    """Mean loss per explanation token over the whole split."""
    model.eval()
    total = tokens = 0
    for ids, labels in loader:
        ids, labels = ids.to(device), labels.to(device)
        count = (labels != IGNORE).sum().item()
        total += model(ids, labels)[1].item() * count
        tokens += count
    model.train()
    return total / tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/tokenizer.json"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"),
                        help="gets model.pt and tokenizer.json")
    parser.add_argument("--log", type=Path, default=Path("results/training_log.json"))
    parser.add_argument("--no-augment", action="store_true", help="keep the logs as they are (for comparison)")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(args.checkpoint_dir / "tokenizer.json")  # the folder then holds all the model needs
    loaders = {}
    for name in ("train", "val"):
        dataset = LogDataset(read_jsonl(args.data_dir / f"{name}.jsonl"), tokenizer, config["block_size"])
        loaders[name] = DataLoader(dataset, config["batch_size"], shuffle=name == "train", collate_fn=collate)

    model_config = {"vocab_size": len(tokenizer), **{key: config[key] for key in MODEL_KEYS}}
    model = TelemetryGPT(**model_config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"device: {device}, parameters: {parameters:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    steps = config["epochs"] * len(loaders["train"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    history, best, best_epoch = [], float("inf"), 0
    start = time.time()
    for epoch in range(1, config["epochs"] + 1):
        too_long = 0  # restyled logs that did not fit in block_size and kept their format
        if not args.no_augment:
            too_long = loaders["train"].dataset.restyle(random.Random(f"augment-{config['seed']}-{epoch}"))
        running = 0.0
        for ids, labels in loaders["train"]:
            _, loss = model(ids.to(device), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            scheduler.step()
            running += loss.item()
        train_loss = running / len(loaders["train"])
        val_loss = validation_loss(model, loaders["val"], device)
        minutes = (time.time() - start) / 60
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4),
                        "too_long": too_long})
        print(f"epoch {epoch}: train {train_loss:.4f}, val {val_loss:.4f}, {minutes:.1f} min", flush=True)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save({"config": model_config, "model": model.state_dict()}, args.checkpoint_dir / "model.pt")

    write_json({
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "parameters": parameters,
        "minutes": round((time.time() - start) / 60, 1),
        "config": config,
        "augment": not args.no_augment,
        "best_epoch": best_epoch,  # the epoch of the saved weights (compared before rounding)
        "history": history,
    }, args.log)


if __name__ == "__main__":
    main()
