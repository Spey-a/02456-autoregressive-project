"""Phase 2, step 1: train the noisy family predictor on a frozen generator.

    uv run python train_classifier.py --checkpoint checkpoints/gru.pt --epochs 5

Produces checkpoints/<name>_clf.pt and results/prefix_accuracy.csv -- the second of which
is a figure for your report: how much of a protein do you have to see before you know what
family it is?

WHAT IS BEING TRAINED. The generator's weights are frozen. Only the small head on top
learns. One forward pass of a 95-residue protein gives 95 hidden states, each summarising a
different-length prefix, and the head is asked to name the family from every one of them --
with the same label, because every prefix of an HU protein is a prefix of an HU protein.

THE LOSS is the same categorical NLL as Phase 1, just over 3 classes instead of 23 tokens.
Positions past the end of a protein are masked out with IGNORE_INDEX, exactly as before.

A PREDICTION TO CHECK. A unigram model told the correct family gains only 0.033 nats over
one that is not, so amino-acid COMPOSITION barely separates these three families -- almost
all the signal is in the ORDER of residues. So accuracy should start at chance (1/3, since
the classes are balanced) and climb only as the prefix gets long enough to show structure.
Whether that holds is a result worth reporting either way.
"""

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import FAMILIES, IGNORE_INDEX, ProteinDataset
from protgen.models import build_model
from protgen.models.classifier import FamilyHead, GuidedGenerator


def prefix_accuracy(model, dataset, device, positions, batch_size=512):
    """Accuracy as a function of how many residues the classifier has seen.

    Position i of the trunk's output has seen x_<=i, which is <BOS> plus i residues. So
    "prefix length i" means index i in the hidden states.
    """
    model.eval()
    lengths = torch.tensor(dataset.lengths)
    correct = {i: [0, 0] for i in positions}       # position -> [n_correct, n_total]

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            x = dataset.tokens[start:start + batch_size].to(device)
            y = dataset.labels[start:start + batch_size].to(device)
            lens = lengths[start:start + batch_size].to(device)
            pred = model.family_logits(x).argmax(-1)       # (B, T)
            for i in positions:
                valid = lens >= i                          # only proteins this long
                if valid.any():
                    correct[i][0] += (pred[valid, i] == y[valid]).sum().item()
                    correct[i][1] += int(valid.sum())

    return {i: (c / n if n else float("nan"), n) for i, (c, n) in correct.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True,
                   help="a trained generator, e.g. checkpoints/gru.pt")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--width", type=int, default=128, help="hidden width of the head")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    train_ds = ProteinDataset(f"{args.data_dir}/train.csv")
    val_ds = ProteinDataset(f"{args.data_dir}/val.csv")

    # --- rebuild the generator exactly as it was trained, then freeze it ---
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    trunk = build_model(ckpt["model"], ckpt["vocab_size"],
                        max_len=ckpt["max_length"], **ckpt["kwargs"]).to(device)
    trunk.load_state_dict(ckpt["state_dict"])

    if not hasattr(trunk, "hidden_states"):
        raise SystemExit(
            f"{ckpt['model']} has no hidden_states(); use a gru, lstm or transformer "
            "checkpoint. The MLP has no per-prefix representation to read."
        )

    # Infer the trunk's hidden width rather than hard-coding it, so the same script works
    # for a GRU of any size and for the Transformer.
    with torch.no_grad():
        hidden_dim = trunk.hidden_states(train_ds.tokens[:1].to(device)).shape[-1]

    head = FamilyHead(hidden_dim, num_classes=len(FAMILIES),
                      width=args.width, dropout=args.dropout).to(device)
    model = GuidedGenerator(trunk, head).to(device).freeze_trunk()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"trunk: {ckpt['model']}, hidden {hidden_dim}, {frozen:,} frozen parameters")
    print(f"head : {trainable:,} trainable parameters")
    print(f"chance level: {1/len(FAMILIES):.3f}  (the classes are balanced)")

    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    def epoch_loss(ds):
        """Mean NLL per prefix on a split, in nats."""
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(ds), 512):
                x = ds.tokens[s:s + 512].to(device)
                t = ds.tokens_shifted[s:s + 512].to(device)
                y = ds.labels[s:s + 512].to(device)
                logits = model.family_logits(x)
                target = y[:, None].expand(-1, x.shape[1]).clone()
                target[t == IGNORE_INDEX] = IGNORE_INDEX
                total += F.cross_entropy(logits.reshape(-1, len(FAMILIES)),
                                         target.reshape(-1),
                                         ignore_index=IGNORE_INDEX,
                                         reduction="sum").item()
                n += int((target != IGNORE_INDEX).sum())
        return total / n

    best, best_state = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        head.train()
        running, nb = 0.0, 0
        for x, t, y, _length in loader:
            x, t, y = x.to(device), t.to(device), y.to(device)
            logits = model.family_logits(x)                  # (B, T, 3)

            # The same family label at every position -- every prefix of an HU protein is
            # a prefix of an HU protein -- except where the protein has ended.
            target = y[:, None].expand(-1, x.shape[1]).clone()
            target[t == IGNORE_INDEX] = IGNORE_INDEX

            loss = F.cross_entropy(logits.reshape(-1, len(FAMILIES)),
                                   target.reshape(-1), ignore_index=IGNORE_INDEX)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
            nb += 1

        val = epoch_loss(val_ds)
        mark = ""
        if val < best:
            best = val
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            mark = "  *saved*"
        print(f"epoch {epoch}  train {running/nb:.4f}  val {val:.4f} nats  "
              f"(perplexity {math.exp(val):.3f} of 3){mark}")

    head.load_state_dict(best_state)

    # --- the figure: accuracy against prefix length ---
    positions = [1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100]
    acc = prefix_accuracy(model, val_ds, device, positions)

    print("\naccuracy by prefix length (validation):")
    print(f"{'residues seen':>14} {'accuracy':>9} {'n':>7}")
    for i in positions:
        a, n = acc[i]
        print(f"{i:>14} {a:>9.3f} {n:>7}")

    Path("results").mkdir(exist_ok=True)
    with open("results/prefix_accuracy.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prefix_length", "accuracy", "n"])
        for i in positions:
            a, n = acc[i]
            w.writerow([i, round(a, 4), n])
    print("\nwrote results/prefix_accuracy.csv  <- plot this; it is a report figure")

    Path("checkpoints").mkdir(exist_ok=True)
    name = Path(args.checkpoint).stem
    out = Path("checkpoints") / f"{name}_clf.pt"
    torch.save({"generator_checkpoint": args.checkpoint,
                "hidden_dim": hidden_dim, "width": args.width,
                "num_classes": len(FAMILIES), "seed": args.seed,
                "head_state_dict": head.state_dict()}, out)
    print(f"wrote {out}")
    print(f"\nNext:  uv run python sample_guided.py --checkpoint {args.checkpoint} "
          f"--classifier {out} --family HU --lam 1.0")


if __name__ == "__main__":
    main()
