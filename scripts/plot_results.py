"""The two-axis figure: novelty against foldability.

    uv run python scripts/plot_results.py

Reads every results/eval/<name>/summary.csv and plots nearest_identity_median against
mean_plddt, with the two controls drawn as rails. Writes results/figures/novelty_vs_plddt.png
and .pdf.

WHY THIS IS THE FIGURE. Neither axis means anything alone. A model that copies the training
set scores superbly on pLDDT and is worthless; a model emitting random residues is perfectly
novel and equally worthless. Only the pair says anything, and only against the controls:
real test proteins fix the top-right, their shuffles the bottom-left. A good generative
model sits high on pLDDT while staying well left of the real control on identity.

It is also the figure Phases 2 and 3 extend rather than replace -- each guidance strength
adds a point, so the lambda and w sweeps become trajectories across the same plane. Build it
now and the rest of the project fills it in.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # no display on a cluster node
import matplotlib.pyplot as plt
import pandas as pd

# Controls get their own treatment: they are reference lines, not results.
CONTROLS = {"control_real": "real test proteins",
            "control_shuffled": "same proteins, shuffled"}
SKIP = {"mock_data"}                     # the repo's demo set, not ours


def load():
    rows = []
    for summary in sorted(Path("results/eval").glob("*/summary.csv")):
        df = pd.read_csv(summary)
        if "setting" not in df.columns:
            df.insert(0, "setting", summary.parent.name)
        rows.append(df)
    if not rows:
        raise SystemExit("No results/eval/*/summary.csv found.")
    return pd.concat(rows, ignore_index=True).drop_duplicates("setting", keep="last")


def main():
    df = load()
    df = df[~df.setting.isin(SKIP)]
    if "mean_plddt" not in df.columns:
        raise SystemExit("No mean_plddt column: nothing has been folded yet "
                         "(run eval.py with --fold on a GPU).")
    df = df.dropna(subset=["mean_plddt", "nearest_identity_median"])

    fig, ax = plt.subplots(figsize=(7.0, 5.0))

    # --- the rails ---
    for name, label in CONTROLS.items():
        row = df[df.setting == name]
        if row.empty:
            continue
        x = float(row.nearest_identity_median.iloc[0])
        y = float(row.mean_plddt.iloc[0])
        colour = "#2E7D32" if name == "control_real" else "#B5462F"
        ax.axhline(y, color=colour, ls="--", lw=1, alpha=0.5)
        ax.axvline(x, color=colour, ls="--", lw=1, alpha=0.5)
        ax.scatter(x, y, s=130, marker="D", color=colour, zorder=5,
                   edgecolor="white", linewidth=1.2, label=label)

    # --- pLDDT interpretation bands, so a reader needs no table ---
    for lo, hi, text in [(90, 100, "very high"), (70, 90, "confident"),
                         (50, 70, "low"), (0, 50, "very low")]:
        ax.axhspan(lo, hi, color="#1F2A44", alpha=0.03)
        ax.text(0.012, (lo + hi) / 2, text, fontsize=7, color="#5A6478",
                va="center", transform=ax.get_yaxis_transform())

    # --- the models ---
    models = df[~df.setting.isin(CONTROLS)]
    for _, r in models.iterrows():
        ax.scatter(r.nearest_identity_median, r.mean_plddt, s=110,
                   color="#2F6FB3", zorder=6, edgecolor="white", linewidth=1.2)
        ax.annotate(r.setting, (r.nearest_identity_median, r.mean_plddt),
                    textcoords="offset points", xytext=(9, 5),
                    fontsize=10, fontweight="bold", color="#1F2A44")

    ax.set_xlabel("median identity to nearest training sequence\n"
                  "(left = novel, right = copied)")
    ax.set_ylabel("mean pLDDT  (ESMFold confidence)")
    ax.set_title("Generated sequences: novelty against foldability", pad=12)
    ax.set_ylim(30, 100)
    ax.set_xlim(0.15, 0.80)
    ax.grid(alpha=0.15)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "novelty_vs_plddt.png", dpi=200)
    fig.savefig(out / "novelty_vs_plddt.pdf")     # vector, for the LaTeX report
    print(f"wrote {out/'novelty_vs_plddt.png'} and .pdf")
    print(df[["setting", "nearest_identity_median", "mean_plddt"]].to_string(index=False))


if __name__ == "__main__":
    main()
