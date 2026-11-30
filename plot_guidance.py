

import argparse
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = {
    "guidance": ("Classifier guidance", "--", "o"),
    "cfg": ("Classifier-free guidance", "-", "s"),
}
COLORS = {"AcyP": "#2ca02c", "HPr": "#d62728", "HU": "#1f77b4"}


def load(method, family, results_dir):
    """One sweep, with the folded metrics joined on where they exist."""
    path = results_dir / f"{method}_sweep_{family}.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path).sort_values("lam").reset_index(drop=True)

    for column in ("mean_plddt", "nearest_identity_median", "frac_unique"):
        table[column] = float("nan")
    for i, row in table.iterrows():
        summary = results_dir / "eval" / Path(row["csv"]).stem / "summary.csv"
        if summary.exists():
            folded = pd.read_csv(summary).iloc[0]
            for column in ("mean_plddt", "nearest_identity_median", "frac_unique"):
                if column in folded:
                    table.at[i, column] = float(folded[column])
    return table


def control(results_dir, name):
    path = results_dir / "eval" / name / "summary.csv"
    return pd.read_csv(path).iloc[0] if path.exists() else None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--families", nargs="+", default=["HU", "HPr"])
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="results/figures/guidance_comparison.pdf")
    args = p.parse_args()

    results_dir = Path(args.results)
    sweeps = {}
    for method in METHODS:
        for family in args.families:
            table = load(method, family, results_dir)
            if table is not None:
                sweeps[(method, family)] = table
    if not sweeps:
        raise SystemExit(f"no *_sweep_*.csv in {results_dir}")

    # Evenly spaced ticks: the strengths are far from evenly spaced in value, and a log
    # axis cannot show the unguided run at strength 0.
    ordered = sorted({value for t in sweeps.values() for value in t["lam"]})
    position = {value: index for index, value in enumerate(ordered)}

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.3), sharex=True)

    for (method, family), table in sweeps.items():
        label, style, marker = METHODS[method]
        colour = COLORS.get(family, "0.4")
        x = [position[value] for value in table["lam"]]
        left.plot(x, table[f"frac_{family}"], linestyle=style, marker=marker,
                  markersize=4, linewidth=1.5, color=colour,
                  label=f"{label} - {family}")
        right.plot(x, table["mean_plddt"], linestyle=style, marker=marker,
                   markersize=4, linewidth=1.5, color=colour)

    left.axhline(1 / 3, color="0.55", linewidth=1, linestyle=":", zorder=1)
    left.annotate("unguided prior", xy=(0.02, 1 / 3),
                  xycoords=("axes fraction", "data"), xytext=(0, 4),
                  textcoords="offset points", fontsize=7, color="0.4")
    left.set_ylabel("Share assigned to the target family")
    left.set_ylim(0, 1.05)

    for name, text in (("control_real", "real proteins"),
                       ("control_shuffled", "shuffled control")):
        row = control(results_dir, name)
        if row is not None:
            right.axhline(row["mean_plddt"], color="0.55", linewidth=1,
                          linestyle=":", zorder=1)
            right.annotate(f"{text} ({row['mean_plddt']:.0f})",
                           xy=(0.02, row["mean_plddt"]),
                           xycoords=("axes fraction", "data"), xytext=(0, 4),
                           textcoords="offset points", fontsize=7, color="0.4")
    right.set_ylabel("Mean pLDDT")
    right.set_ylim(35, 97)

    for axis in (left, right):
        axis.set_xticks(range(len(ordered)))
        axis.set_xticklabels([f"{value:g}" for value in ordered])
        axis.set_xlabel("Guidance strength  ($\\lambda$ or $w$)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)

    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.5, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, -0.06))

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")

    for (method, family), table in sorted(sweeps.items()):
        if table["mean_plddt"].notna().any():
            best = table.loc[table["mean_plddt"].idxmax()]
            print(f"{METHODS[method][0]:<28} {family:<5} best pLDDT "
                  f"{best['mean_plddt']:5.1f} at strength {best['lam']:g} "
                  f"(hit rate {best[f'frac_{family}']:.3f}, "
                  f"identity {best['nearest_identity_median']:.3f})")
        else:
            print(f"{METHODS[method][0]:<28} {family:<5} not folded yet")
    print(f"\nwrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
