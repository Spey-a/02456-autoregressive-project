"""Phase 2, step 2: classifier guidance -- steer generation toward a chosen family.

    # one setting
    uv run python sample_guided.py --checkpoint checkpoints/gru.pt \
        --classifier checkpoints/gru_clf.pt --family HU --lam 2.0 --num 256

    # the sweep that makes the figure
    uv run python sample_guided.py --checkpoint checkpoints/gru.pt \
        --classifier checkpoints/gru_clf.pt --family HU --sweep 0 0.5 1 2 5 10 --num 256

THE MATHS, in three lines. Start from the conditional you want and apply Bayes' rule to the
pair (x_i, y) with the prefix held fixed:

    Pr(x_i | x_<i, y) = Pr(y | x_<=i) Pr(x_i | x_<i) / Pr(y | x_<i)
                      ~ Pr(y | x_<=i) Pr(x_i | x_<i)

The denominator Pr(y | x_<i) does not depend on x_i -- the prefix is already decided and we
are only choosing which of 20 residues comes next -- so it is one constant across all
candidates and vanishes when the softmax renormalises. In log space, with a strength lambda:

    log p~(x_i | x_<i, y) = log p_theta(x_i | x_<i) + lambda * log p_phi(y | x_<=i)

At lambda = 1 this is exactly the Bayes posterior. Above 1 it is not a posterior of
anything -- it over-weights the classifier, trading protein-likeness for family-likeness.
Characterising that trade-off IS the project.

THE COST. p_phi(y | x_<=i) depends on x_i, the token not yet chosen, so the classifier must
be consulted for EVERY candidate: |A| evaluations per generated token. The saving grace is
that all candidates share one prefix and therefore one trunk state, so a single batched
step covers all of them. This is the cost classifier-free guidance exists to avoid, and
Phase 3 will show how.
"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from protgen.data import FAMILIES, ProteinDataset
from protgen.models import build_model
from protgen.models.classifier import FamilyHead, GuidedGenerator, hidden_from_state

PAD, BOS, EOS = 0, 1, 2
N_SPECIAL = 3          # ids 0,1,2; the 20 amino acids are 3..22


@torch.no_grad()
def generate_guided(model, num, target, vocab_size, lam=0.0, max_len=127,
                    temperature=1.0, device="cpu", seed=0, batch_size=256):
    """Sample `num` sequences, nudged toward family index `target` with strength `lam`.

    lam = 0 reduces exactly to ordinary unguided sampling (the classifier term is
    multiplied by zero), so the same code path produces the baseline -- which means the
    comparison is genuinely like-for-like rather than two different samplers.
    """
    torch.manual_seed(seed)
    model.eval()
    out = []

    while len(out) < num:
        B = min(batch_size, num - len(out))
        state = None
        token = torch.full((B,), BOS, dtype=torch.long, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        rows = [[] for _ in range(B)]

        for _ in range(max_len):
            state, logits = model.trunk.step(state, token)
            logp = F.log_softmax(logits / temperature, dim=-1)      # (B, V)

            if lam != 0.0:
                # Every candidate next token, evaluated from the SAME trunk state.
                # repeat_interleave on the state and repeat on the candidates line them
                # up so one batched step covers all B*V combinations at once -- turning
                # V sequential classifier calls into one call with a V-times bigger batch.
                cands = torch.arange(vocab_size, device=device).repeat(B)     # (B*V,)
                if isinstance(state, tuple):                                  # LSTM
                    cand_state = tuple(s.repeat_interleave(vocab_size, dim=1) for s in state)
                elif state.dim() == 3:                                        # GRU
                    cand_state = state.repeat_interleave(vocab_size, dim=1)
                else:                                                         # Transformer
                    cand_state = state.repeat_interleave(vocab_size, dim=0)

                cand_state, _ = model.trunk.step(cand_state, cands)
                h = hidden_from_state(model.trunk, cand_state)                # (B*V, hidden)
                logp_y = F.log_softmax(model.head(h), dim=-1)[:, target]      # (B*V,)
                logp = F.log_softmax(logp + lam * logp_y.view(B, vocab_size), dim=-1)

            token = torch.multinomial(logp.exp(), 1).squeeze(1)
            token = torch.where(done, torch.full_like(token, EOS), token)

            for b in range(B):
                t = int(token[b])
                if not done[b] and t not in (PAD, BOS, EOS):
                    rows[b].append(t)
            done |= token == EOS
            if bool(done.all()):
                break

        out.extend(rows)

    return out[:num]


@torch.no_grad()
def classify_finished(model, seqs, device):
    """Score completed sequences with the family head, reading the last real position.

    NOTE, and put this in the report: for guided samples this is CIRCULAR -- the classifier
    that chose the tokens is now marking its own work, and it would happily award full marks
    to a string that maximises its own logit while folding into nothing. It is a useful
    diagnostic, not evidence. The honest reading comes from pLDDT beside it, and from
    scoring with a classifier that did not do the guiding.
    """
    counts = [0] * len(FAMILIES)
    scored = 0
    for s in seqs:
        if len(s) < 5:
            continue
        x = torch.tensor([BOS] + s + [EOS], device=device)[None]
        pred = int(model.family_logits(x)[0, len(s)].argmax())
        counts[pred] += 1
        scored += 1
    return counts, scored


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--classifier", required=True)
    p.add_argument("--family", default="HU", choices=list(FAMILIES))
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--sweep", type=float, nargs="+", default=None,
                   help="several lambdas in one run, e.g. --sweep 0 0.5 1 2 5 10")
    p.add_argument("--num", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0,
                   help="keep at 1.0 while sweeping lambda, or the two knobs confound")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")

    gen_ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    trunk = build_model(gen_ckpt["model"], gen_ckpt["vocab_size"],
                        max_len=gen_ckpt["max_length"], **gen_ckpt["kwargs"]).to(device)
    trunk.load_state_dict(gen_ckpt["state_dict"])

    clf_ckpt = torch.load(args.classifier, map_location=device, weights_only=False)
    head = FamilyHead(clf_ckpt["hidden_dim"], num_classes=clf_ckpt["num_classes"],
                      width=clf_ckpt["width"]).to(device)
    head.load_state_dict(clf_ckpt["head_state_dict"])
    model = GuidedGenerator(trunk, head).to(device).freeze_trunk()

    target = FAMILIES.index(args.family)
    V = gen_ckpt["vocab_size"]
    decoder = ProteinDataset(f"{args.data_dir}/train.csv")
    lams = args.sweep if args.sweep is not None else [args.lam]

    print(f"generator  {args.checkpoint} ({gen_ckpt['model']})")
    print(f"classifier {args.classifier}")
    print(f"target     {args.family} (index {target})\n")
    print(f"{'lambda':>7} | " + " ".join(f"{f:>6}" for f in FAMILIES)
          + " | med len | out")
    print("-" * 72)

    Path("results/sequences").mkdir(parents=True, exist_ok=True)
    rows = []

    for lam in lams:
        seqs = generate_guided(model, args.num, target, V, lam=lam,
                               max_len=gen_ckpt["max_length"] - 2,
                               temperature=args.temperature, device=device,
                               seed=args.seed)
        counts, scored = classify_finished(model, seqs, device)
        frac = [c / scored if scored else float("nan") for c in counts]
        lengths = sorted(len(s) for s in seqs)
        med = lengths[len(lengths) // 2]

        stem = f"{Path(args.checkpoint).stem}_guided_{args.family}_lam{lam:g}"
        out_path = Path("results/sequences") / f"{stem}.csv"
        strings = [decoder.decode(torch.tensor(s, dtype=torch.long)) for s in seqs]
        with out_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sequence"])
            w.writerows([[s] for s in strings])

        print(f"{lam:>7g} | " + " ".join(f"{f:>6.2f}" for f in frac)
              + f" | {med:>7} | {out_path.name}")
        rows.append({"family": args.family, "lam": lam, "n": args.num,
                     "median_length": med, "csv": str(out_path),
                     **{f"frac_{f}": round(frac[i], 4) for i, f in enumerate(FAMILIES)}})

    Path("results").mkdir(exist_ok=True)
    sweep_csv = Path("results") / f"guidance_sweep_{args.family}.csv"
    with sweep_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {sweep_csv}")
    print("\nThe membership column is measured with the SAME classifier that did the")
    print("guiding, so it is circular. Fold these sets to get the honest axis:")
    print("    bsub < hpc/eval.sh        (add the new CSVs to the list first)")


if __name__ == "__main__":
    main()
