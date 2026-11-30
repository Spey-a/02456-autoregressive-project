

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_PERPLEXITY = 20  # uniform over the 20 amino acids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", nargs="+", help="results/history/<name>.json")
    p.add_argument("--out", default="results/figures/learning_curve.pdf")
    p.add_argument("--best-epoch", type=int, default=None,
                   help="mark this epoch (default: the lowest val loss)")
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(5.2, 3.4))

    for path in args.history:
        history = json.loads(Path(path).read_text())
        name = Path(path).stem
        epochs = [h["epoch"] for h in history]
        train = [h["train_loss"] for h in history]
        val = [h["val_loss"] for h in history]

        best = args.best_epoch or min(history, key=lambda h: h["val_loss"])["epoch"]
        best_loss = next(h["val_loss"] for h in history if h["epoch"] == best)

        line, = ax.plot(epochs, train, linewidth=1.6, label=f"{name} train")
        ax.plot(epochs, val, linewidth=1.6, linestyle="--", color=line.get_color(),
                label=f"{name} val  (best {best_loss:.3f}, ppl {math.exp(best_loss):.2f})")
        ax.plot([best], [best_loss], marker="o", markersize=5,
                color=line.get_color(), zorder=5)

    ax.axhline(math.log(RANDOM_PERPLEXITY), color="0.55", linewidth=1,
               linestyle=":", zorder=1)
    ax.annotate(f"uniform baseline (ppl {RANDOM_PERPLEXITY})",
                xy=(0.015, math.log(RANDOM_PERPLEXITY)), xycoords=("axes fraction", "data"),
                xytext=(0, -11), textcoords="offset points",
                fontsize=7.5, ha="left", color="0.4")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss (nats / token)")
    ax.set_xlim(1, max(h["epoch"] for h in json.loads(Path(args.history[0]).read_text())))
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=1,
              borderaxespad=0.2, labelspacing=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    right = ax.secondary_yaxis("right", functions=(np.exp, np.log))
    right.set_ylabel("Perplexity")
    right.spines["right"].set_visible(False)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
