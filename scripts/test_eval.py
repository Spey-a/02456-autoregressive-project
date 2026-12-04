"""Final held-out evaluation. Run this ONCE, when the models are finished.

    uv run python scripts/test_eval.py checkpoints/mlp.pt checkpoints/gru.pt

Reports negative log-likelihood and perplexity per residue on data/test.csv, writes
results/test_results.csv, and prints the baselines beside your numbers so the table is
directly usable in the report.

WHY THIS IS A SEPARATE SCRIPT, AND WHY "ONCE". Everything up to now has been measured on
the VALIDATION split: that is what chose the stopping epoch, and what you would look at if
you tuned a learning rate. The test split has influenced nothing. The moment you use it to
pick between models or settings, it stops being a held-out estimate of generalisation and
becomes just another validation set -- silently, with no error message.

So: run this when the models are final, put the numbers in the report, and do not go back
and change a hyperparameter because you did not like what you saw. If you do, say so.
"""

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models import build_model

# Computed on this dataset: a model that guesses uniformly, and one that knows only the
# marginal amino-acid frequencies of the training set.
UNIFORM_NLL = 2.996
UNIGRAM_NLL = 2.803


def evaluate(model, dataset, device, vocab_size, batch_size=512):
    """Mean NLL per predicted token over the whole split, in nats.

    Summed and divided once, not averaged over batch averages -- batches hold different
    numbers of real tokens, so averaging averages would over-weight short proteins.
    """
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            x = dataset.tokens[i:i + batch_size].to(device)
            t = dataset.tokens_shifted[i:i + batch_size].to(device)
            total += F.cross_entropy(model(x).reshape(-1, vocab_size), t.reshape(-1),
                                     ignore_index=IGNORE_INDEX,
                                     reduction="sum").item()
            n += int((t != IGNORE_INDEX).sum())
    return total / n


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", help="one or more .pt files")
    p.add_argument("--split", default="test", choices=["test", "val"],
                   help="which split to score (default: test)")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    ds = ProteinDataset(f"{args.data_dir}/{args.split}.csv")
    print(f"{args.split}: {len(ds)} proteins, device {device}\n")

    print(f"{'model':<16}{'params':>12}{'NLL':>10}{'perplexity':>13}")
    print("-" * 51)
    print(f"{'uniform (20)':<16}{'-':>12}{UNIFORM_NLL:>10.3f}"
          f"{math.exp(UNIFORM_NLL):>13.2f}")
    print(f"{'unigram':<16}{20:>12,}{UNIGRAM_NLL:>10.3f}"
          f"{math.exp(UNIGRAM_NLL):>13.2f}")

    rows = []
    for path in args.checkpoints:
        ck = torch.load(path, map_location=device, weights_only=False)
        model = build_model(ck["model"], ck["vocab_size"],
                            max_len=ck["max_length"], **ck["kwargs"]).to(device)
        model.load_state_dict(ck["state_dict"])
        nll = evaluate(model, ds, device, ck["vocab_size"])
        name = Path(path).stem
        print(f"{name:<16}{model.num_parameters:>12,}{nll:>10.3f}"
              f"{math.exp(nll):>13.2f}")
        rows.append({"name": name, "model": ck["model"],
                     "params": model.num_parameters, "split": args.split,
                     "nll": round(nll, 4), "perplexity": round(math.exp(nll), 2)})

    out = Path("results") / f"{args.split}_results.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()