"""Draw the validation figures from the summary tables in validation_results/."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "validation_results")
NAVY, GOLD, GRAY, INK = "#003057", "#B3A369", "#8C8C8C", "#2B2B2B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def bands():
    b = pd.read_csv(os.path.join(RES, "exploratory_distance_bands.csv"))
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    x = np.arange(len(b))
    ax.bar(x, b.mean_rate_per_1000, width=0.55, color=NAVY)
    for i, r in b.iterrows():
        ax.text(i, r.mean_rate_per_1000 + 0.02, f"{r.mean_rate_per_1000:.2f}", ha="center", color=INK)
        ax.text(i, -0.09, f"{int(r.pairs):,} pairs\n{int(r.moves):,} moves", ha="center", va="top",
                fontsize=9, color=GRAY)
    ax.set_xticks(x, [f"Distance {s}" for s in b.band])
    ax.set_ylabel("Moves per 1,000 workers in origin job\n(mean across occupation pairs)")
    ax.set_ylim(0, max(b.mean_rate_per_1000) * 1.2)
    ax.yaxis.grid(True, color="#E6E6E6"); ax.set_axisbelow(True)
    ax.set_title("Observed job moves fall as skill distance grows", loc="left", color=INK, fontsize=12)
    fig.text(0.01, 0.01, "IPUMS CPS ASEC 2020-2026, employed 18-64, allocated OCCLY dropped, one record per person.",
             fontsize=7.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(HERE, "fig_validation_bands.png")); plt.close(fig)


def robustness():
    r = pd.read_csv(os.path.join(RES, "robustness_summary.csv"))
    names = {"baseline": "All records", "no_alloc": "Allocated OCCLY dropped",
             "one_per_id": "One record per person", "main": "Main: both restrictions",
             "weighted": "Main, ASEC weights", "one_to_one": "Main, one-to-one codes"}
    r["label"] = r.spec.map(names)
    rr = np.exp(r.dist_chc_coef); lo = np.exp(r.dist_chc_coef - 1.96 * r.dist_chc_se)
    hi = np.exp(r.dist_chc_coef + 1.96 * r.dist_chc_se)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    y = np.arange(len(r))[::-1]
    cols = [GOLD if s == "main" else NAVY for s in r.spec]
    ax.hlines(y, lo, hi, color=cols, lw=2)
    ax.scatter(rr, y, s=64, color=cols, zorder=3, edgecolor="white", linewidth=2)
    for yi, v, n in zip(y, rr, r.movers):
        ax.text(1.01, yi, f"{v:.2f}  ({int(n):,} movers)", va="center", fontsize=9, color=INK,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y, r.label)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Rate ratio of moves per 1 SD of CHC-weighted distance (95% CI)")
    ax.xaxis.grid(True, color="#E6E6E6"); ax.set_axisbelow(True)
    ax.set_title("Distance effect holds in every specification", loc="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    fig.savefig(os.path.join(HERE, "fig_validation_robustness.png")); plt.close(fig)


def groups():
    g = pd.read_csv(os.path.join(RES, "exploratory_implied_weights.csv"))
    nice = {"ab_gf": "Gf abilities", "ab_gc": "Gc abilities", "ab_physical": "Physical abilities",
            "ab_sensory": "Sensory abilities", "ab_other": "Other abilities", "sk_gf": "Gf-like skills",
            "sk_gc": "Gc-like skills", "sk_physical": "Physical skills", "sk_other": "Other skills"}
    g["label"] = g.group.map(nice)
    g = g.sort_values("coef", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    y = np.arange(len(g))
    ax.axvline(0, color=GRAY, lw=1)
    ax.hlines(y, g.coef - 1.96 * g.se, g.coef + 1.96 * g.se, color=NAVY, lw=2)
    ax.scatter(g.coef, y, s=64, color=NAVY, zorder=3, edgecolor="white", linewidth=2)
    for yi, wt in zip(y, g.framework_weight):
        ax.text(1.01, yi, f"weight {wt:.1f}", va="center", fontsize=9, color=GRAY,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y, g.label)
    ax.set_xlabel("Penalty on moves per SD of squared gap (more negative = gap matters more)")
    ax.xaxis.grid(True, color="#E6E6E6"); ax.set_axisbelow(True)
    ax.set_title("Which gaps deter moves? (exploratory)", loc="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    fig.savefig(os.path.join(HERE, "fig_validation_groups.png")); plt.close(fig)


if __name__ == "__main__":
    bands(); robustness(); groups()
    print("Figures written: fig_validation_bands.png, fig_validation_robustness.png, fig_validation_groups.png")
