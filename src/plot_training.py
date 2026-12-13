"""Plot the training and validation loss of every epoch, for the final model and
the comparison model without random formats (results/plots/loss_curve.png).

Run: python -m src.plot_training
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save images without opening a window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullLocator  # noqa: E402

from src.data_stats import COLORS, MUTED, style  # noqa: E402

RUNS = {"Final model (random formats)": Path("results/training_log.json"),
        "Without random formats": Path("results/no_augment/training_log.json")}
LINES = {"train": ("training", "-"), "val": ("validation", "--")}  # label and line style


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/plots/loss_curve.png"))
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, path) in zip(axes, RUNS.items()):
        log = json.loads(path.read_text(encoding="utf-8"))
        epochs = [h["epoch"] for h in log["history"]]
        for name, (label, line_style) in LINES.items():
            losses = [h[f"{name}_loss"] for h in log["history"]]
            ax.plot(epochs, losses, line_style, color=COLORS[name], linewidth=2, label=label)
        best = log["best_epoch"]
        best_loss = log["history"][best - 1]["val_loss"]  # the saved weights come from this epoch
        ax.plot([best], [best_loss], "o", color=COLORS["val"], markersize=8, markeredgecolor="white")
        ax.set_title(f"{title}\nbest epoch {best}, validation loss {best_loss:.4f}", fontsize=10, loc="left")
        ax.set_xlabel("epoch", color=MUTED)
        ax.set_xticks(epochs)
        ax.set_yscale("log")
        ax.set_yticks([0.1, 0.2, 0.5, 1.0])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(NullLocator())
        style(ax, "y")
    axes[0].set_ylabel("loss on the explanation (log scale)", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
