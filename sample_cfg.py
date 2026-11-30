
import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from protgen.data import FAMILIES
from protgen.models import build_model
from protgen.models.classifier import FamilyHead, GuidedGenerator

PAD, BOS, EOS = 0, 1, 2
N_SPECIAL = 3          # ids 0,1,2; the 20 amino acids are 3..22


@torch.no_grad()
def generate_cfg(model, num, target, w=1.0, max_len=127, temperature=1.0,
                 device="cpu", seed=0, batch_size=256):
    """Return a list of `num` token lists, extrapolated towards family `target`."""
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    out = []

    while len(out) < num:
        n = min(batch_size, num - len(out))

        # Rows 0..n-1 carry the family, rows n..2n-1 the null label. Both halves see the
        # same tokens, so one step covers the conditional and unconditional branches.
        labels = torch.cat([
            torch.full((n,), target, dtype=torch.long, device=device),
            torch.full((n,), model.null_label, dtype=torch.long, device=device),
        ])
        token = torch.full((2 * n,), BOS, dtype=torch.long, device=device)
        state = None
        rows = [[] for _ in range(n)]
        done = torch.zeros(n, dtype=torch.bool, device=device)

        for _ in range(max_len):
            state, logits = model.step(state, token, labels)
            conditional, unconditional = logits[:n], logits[n:]
            guided = unconditional + w * (conditional - unconditional)

            # Never emit <PAD> or <BOS>; <EOS> stays available so the model can stop.
            guided[:, PAD] = float("-inf")
            guided[:, BOS] = float("-inf")
            probabilities = F.softmax(guided / temperature, dim=-1)
            drawn = torch.multinomial(probabilities.cpu(), 1, generator=generator)
            drawn = drawn.squeeze(1).to(device)

            for b in range(n):
                t = int(drawn[b])
                if not done[b] and t not in (PAD, BOS, EOS):
                    rows[b].append(t)
            done |= drawn == EOS
            if bool(done.all()):
                break

            token = drawn.repeat(2)

        out.extend(rows)

    return out[:num]


@torch.no_grad()
def classify_finished(scorer, seqs, device):
    """Score completed sequences with the Phase 2 family head."""
    counts = [0] * len(FAMILIES)
    scored = 0
    for s in seqs:
        if len(s) < 5:
            continue
        x = torch.tensor([BOS] + s + [EOS], device=device)[None]
        counts[int(scorer.family_logits(x)[0, len(s)].argmax())] += 1
        scored += 1
    return counts, scored


def decode(tokens):
    """Token ids -> an amino-acid string."""
    from protgen.data import AA
    return "".join(AA[t - N_SPECIAL] for t in tokens)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/crnn.pt",
                   help="the conditional model")
    p.add_argument("--classifier", required=True,
                   help="the Phase 2 head, used only to score the finished samples")
    p.add_argument("--trunk", default=None,
                   help="trunk for the scoring head (default: the one it was trained on)")
    p.add_argument("--family", default="HU", choices=list(FAMILIES))
    p.add_argument("--w", type=float, default=1.0)
    p.add_argument("--sweep", type=float, nargs="+", default=None,
                   help="several weights in one run, e.g. --sweep 0 1 2 5 10")
    p.add_argument("--num", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0,
                   help="keep at 1.0 while sweeping w, or the two knobs confound")
    p.add_argument("--max-len", type=int, default=127)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")

    generator_ckpt = torch.load(args.checkpoint, map_location=device,
                                weights_only=False)
    model = build_model(generator_ckpt["model"], generator_ckpt["vocab_size"],
                        max_len=generator_ckpt["max_length"],
                        **generator_ckpt["kwargs"])
    model.load_state_dict(generator_ckpt["state_dict"])
    model = model.to(device)
    if not getattr(model, "conditional", False):
        raise SystemExit(f"{args.checkpoint} is not a conditional model; "
                         "train one with  train.py --model crnn")

    # The head checkpoint stores the path of the trunk it was trained on rather than the
    # weights, so the trunk is loaded from there -- the Phase 2 generator, not this one.
    classifier_ckpt = torch.load(args.classifier, map_location=device,
                                 weights_only=False)
    trunk_path = args.trunk or classifier_ckpt["generator_checkpoint"]
    trunk_ckpt = torch.load(trunk_path, map_location=device, weights_only=False)
    trunk = build_model(trunk_ckpt["model"], trunk_ckpt["vocab_size"],
                        max_len=trunk_ckpt["max_length"], **trunk_ckpt["kwargs"])
    trunk.load_state_dict(trunk_ckpt["state_dict"])
    head = FamilyHead(classifier_ckpt["hidden_dim"],
                      num_classes=classifier_ckpt["num_classes"],
                      width=classifier_ckpt["width"])
    head.load_state_dict(classifier_ckpt["head_state_dict"])
    scorer = GuidedGenerator(trunk, head).to(device).freeze_trunk()

    target = FAMILIES.index(args.family)
    weights = args.sweep if args.sweep is not None else [args.w]

    Path("results/sequences").mkdir(parents=True, exist_ok=True)
    print(f"{'w':>7} | " + " ".join(f"{f:>6}" for f in FAMILIES)
          + " | median len | file")

    rows = []
    for w in weights:
        seqs = generate_cfg(model, args.num, target, w=w, max_len=args.max_len,
                            temperature=args.temperature, device=device,
                            seed=args.seed)
        counts, scored = classify_finished(scorer, seqs, device)
        fractions = [c / max(scored, 1) for c in counts]
        lengths = sorted(len(s) for s in seqs)
        median = lengths[len(lengths) // 2]

        stem = f"cfg_{args.family}_lam{w:g}".replace(".", "p")
        path = Path("results/sequences") / f"{stem}.csv"
        with path.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sequence", "lam", "target_family", "predicted_family"])
            for s in seqs:
                x = torch.tensor([BOS] + s + [EOS], device=device)[None]
                predicted = FAMILIES[int(scorer.family_logits(x)[0, len(s)].argmax())] \
                    if len(s) >= 5 else ""
                writer.writerow([decode(s), w, args.family, predicted])

        print(f"{w:>7g} | " + " ".join(f"{f:>6.2f}" for f in fractions)
              + f" | {median:>10d} | {path}")
        rows.append({"family": args.family, "lam": w, "n": args.num,
                     "median_length": median, "csv": str(path),
                     **{f"frac_{f}": round(fr, 4)
                        for f, fr in zip(FAMILIES, fractions)}})

    if len(rows) > 1:
        sweep = Path(f"results/cfg_sweep_{args.family}.csv")
        with sweep.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {sweep}")


if __name__ == "__main__":
    main()
