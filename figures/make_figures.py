#!/usr/bin/env python3
"""Regenerate every results figure directly from results/*.csv and artifacts/*.npz.

    python figures/make_figures.py --results results --artifacts artifacts --out figures/out

Produces: fig3_fp_fn_counts.pdf, fig4_operating_points.pdf, fig5_confusion_ctu13.pdf,
          fig6_ctu13_error_rates.pdf, fig7_mask_stress.pdf, fig8_cost_pareto.pdf
Nothing is typed in by hand: a figure is skipped (with a message) if its data are missing.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})
COL_W = 3.45      # IEEE single column, inches
BLUE, ORANGE, GREY, GREEN, RED = "#2b6cb0", "#dd6b20", "#718096", "#2f855a", "#c53030"


def _ms(df, by, col):
    g = df.groupby(by)[col]
    return g.mean(), g.std(ddof=1)


def fig3_fp_fn(res, out, dataset="cicids2017"):
    """FP and FN side by side, every configuration incl. A1-LGBM; no overlapping labels."""
    det = pd.read_csv(os.path.join(res, "detectors.csv"))
    det = det[(det.dataset == dataset) & (det.ablate_ports == True)]
    pol_p = os.path.join(res, "policy.csv")
    frames = [det[["config", "seed", "fp", "fn"]]]
    if os.path.exists(pol_p):
        pol = pd.read_csv(pol_p)
        pol = pol[(pol.dataset == dataset) & (pol.layer4 == "if+ae") & np.isclose(pol.cost_ratio, 5.0)]
        frames.append(pol[["config", "seed", "fp", "fn"]])
    d = pd.concat(frames)
    order = [c for c in ["A1-Neural", "A1-LGBM", "A3-Concat", "A3-Hybrid-GMU", "A4-Thr", "A4C", "A4-DDQN", "A4-PPO"]
             if c in set(d.config)]
    m, s = d.groupby("config")[["fp", "fn"]].mean().loc[order], d.groupby("config")[["fp", "fn"]].std(ddof=1).loc[order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    w = 0.38
    ax.bar(x - w / 2, m.fp, w, yerr=s.fp, color=BLUE, label="FP", capsize=2)
    ax.bar(x + w / 2, m.fn, w, yerr=s.fn, color=ORANGE, label="FN", capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_ylabel("Count on test split")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_fp_fn_counts.pdf"))
    plt.close(fig)


def fig4_operating_points(res, out, dataset="ton_iot"):
    """FPR vs recall plotted from the SAME rows as the policy table (fixes the old coordinate error)."""
    pol = pd.read_csv(os.path.join(res, "policy.csv"))
    pol = pol[(pol.dataset == dataset) & (pol.layer4 == "if+ae") & np.isclose(pol.cost_ratio, 5.0)].copy()
    pol["recall"] = 1 - pol.fnr
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    colors = dict(zip(["A4-Thr", "A4C", "A4-Bandit", "A4-DDQN", "A4-PPO"], [GREY, GREEN, "#805ad5", ORANGE, RED]))
    for c, g in pol.groupby("config"):
        mx, sx, my, sy = 100 * g.fpr.mean(), 100 * g.fpr.std(ddof=1), 100 * g.recall.mean(), 100 * g.recall.std(ddof=1)
        ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt="o", ms=4, capsize=2, color=colors.get(c, "k"), label=c)
    ax.set_xscale("log")
    ax.set_xlabel("FPR (%), log scale")
    ax.set_ylabel("Recall (%)")
    ax.legend(frameon=False, loc="lower right", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_operating_points.pdf"))
    plt.close(fig)
    # self-check: ordering in the figure must match the table
    t = pol.groupby("config")[["fp", "fpr"]].mean().sort_values("fp")
    assert t.fpr.is_monotonic_increasing, "FPR order must follow FP order (same benign denominator)"


def fig5_confusion(art, out, tag="ctu13_ports0"):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8))
    for ax, name, title in zip(axes, ["A1-LGBM", "A4-PPO"], ["A1-LGBM", "A4-PPO"]):
        files = sorted(glob.glob(os.path.join(art, f"{tag}_{name}_test_preds_s*.npz")))
        if not files:
            print(f"  fig5: no predictions for {name}; skipped")
            plt.close(fig)
            return
        cm = np.zeros((2, 2))
        for f in files:
            z = np.load(f)
            for i in (0, 1):
                for j in (0, 1):
                    cm[i, j] += np.sum((z["y"] == i) & (z["yhat"] == j))
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in (0, 1):
            for j in (0, 1):
                ax.text(j, i, f"{100 * cm[i, j]:.2f}%", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black", fontsize=7)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred.\nbenign", "Pred.\nmalicious"], fontsize=6)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["True\nbenign", "True\nmalicious"] if ax is axes[0] else [], fontsize=6)
        ax.set_title(f"{title}\n(pooled, {len(files)} seeds)", fontsize=7)
    fig.subplots_adjust(wspace=0.45, left=0.16, right=0.99, bottom=0.2, top=0.78)   # spec: wspace 0.45
    fig.savefig(os.path.join(out, "fig5_confusion_ctu13.pdf"))
    plt.close(fig)


def fig6_ctu_errors(res, out, dataset="ctu13"):
    """Log-scale FPR/FNR; a zero is shown as a floor marker, never as a log(0) bar."""
    det = pd.read_csv(os.path.join(res, "detectors.csv"))
    det = det[(det.dataset == dataset) & (det.ablate_ports == True)]
    frames = [det[["config", "fpr", "fnr"]]]
    pp = os.path.join(res, "policy.csv")
    if os.path.exists(pp):
        pol = pd.read_csv(pp)
        frames.append(pol[(pol.dataset == dataset) & (pol.layer4 == "if+ae") & np.isclose(pol.cost_ratio, 5.0)
                          & pol.config.isin(["A4C", "A4-PPO"])][["config", "fpr", "fnr"]])
    d = pd.concat(frames)
    order = [c for c in ["A1-Neural", "A1-LGBM", "A2-Semantic", "A3-Concat", "A3-Hybrid-GMU", "A4C", "A4-PPO"]
             if c in set(d.config)]
    m = 100 * d.groupby("config")[["fpr", "fnr"]].mean().loc[order]
    floor = 10 ** np.floor(np.log10(max(m[m > 0].min().min(), 1e-4))) / 2
    x = np.arange(len(order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    for k, (col, c, lab) in enumerate([("fpr", BLUE, "FPR"), ("fnr", ORANGE, "FNR")]):
        xs = x + (k - 0.5) * w
        v = m[col].values
        pos = v > 0
        ax.bar(xs[pos], v[pos], w, color=c, label=lab, bottom=0)
        ax.scatter(xs[~pos], np.full((~pos).sum(), floor * 1.3), marker="v", color=c, s=14, zorder=3)
        for xi, vi in zip(xs, v):
            ax.annotate("0" if vi == 0 else f"{vi:.3g}", (xi, max(vi, floor) * 1.6), ha="center", fontsize=5.5, rotation=90)
    ax.set_yscale("log")
    ax.set_ylim(floor, m.values.max() * 20)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_ylabel("Error rate (%), log scale")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.text(0.99, 0.97, "▼ = exactly 0", transform=ax.transAxes, fontsize=6, va="top", ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig6_ctu13_error_rates.pdf"))
    plt.close(fig)


def fig7_mask(res, out):
    d = pd.read_csv(os.path.join(res, "mask_stress.csv"))
    d = d[d.ablate_ports == True]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W * 2 if False else 7.0, 2.2))
    names = {"A3-Concat": "A3-Concat", "A3-Hybrid-GMU-nomask": "GMU (no mask)", "A3-Hybrid-GMU": "GMU + mask"}
    cols = {"A3-Concat": GREY, "A3-Hybrid-GMU-nomask": ORANGE, "A3-Hybrid-GMU": BLUE}
    for k, g in d.groupby("model"):
        mm, ss = _ms(g, "p_mask", "macro_f1")
        a1.errorbar(mm.index, 100 * mm, yerr=100 * ss, marker="o", ms=3, capsize=2, color=cols[k], label=names[k])
        if k != "A3-Concat":
            gm, gs = _ms(g, "p_mask", "gate_mean")
            a2.errorbar(gm.index, gm, yerr=gs, marker="o", ms=3, capsize=2, color=cols[k], label=names[k])
    a1.set_xlabel("$p_{mask}$"); a1.set_ylabel("Macro-F1 (%)"); a1.legend(frameon=False)
    a2.set_xlabel("$p_{mask}$"); a2.set_ylabel(r"mean gate $\bar z$ (semantic weight)"); a2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig7_mask_stress.pdf"))
    plt.close(fig)


def fig8_pareto(res, out, dataset="ton_iot"):
    pol = pd.read_csv(os.path.join(res, "policy.csv"))
    pol = pol[(pol.dataset == dataset) & (pol.layer4 == "if+ae") & pol.config.isin(["A4C", "A4-PPO"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0))
    for ax, col, lab in zip(axes, ["fpr", "fnr", "op_cost"], ["FPR (%)", "FNR (%)", "Operational cost\n(lower is better)"]):
        for c, color in (("A4C", GREEN), ("A4-PPO", RED)):
            g = pol[pol.config == c]
            mm, ss = _ms(g, "cost_ratio", col)
            k = 100 if col != "op_cost" else 1
            ax.errorbar(mm.index, k * mm, yerr=k * ss, marker="o", ms=3, capsize=2, color=color, label=c)
        ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20]); ax.set_xticklabels(["2", "5", "10", "20"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(r"$\lambda_{FN}/\lambda_{FP}$"); ax.set_ylabel(lab)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig8_cost_pareto.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="figures/out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [("fig3", lambda: fig3_fp_fn(a.results, a.out)), ("fig4", lambda: fig4_operating_points(a.results, a.out)),
            ("fig5", lambda: fig5_confusion(a.artifacts, a.out)), ("fig6", lambda: fig6_ctu_errors(a.results, a.out)),
            ("fig7", lambda: fig7_mask(a.results, a.out)), ("fig8", lambda: fig8_pareto(a.results, a.out))]
    for name, fn in jobs:
        try:
            fn()
            print(f"{name}: written")
        except FileNotFoundError as e:
            print(f"{name}: skipped (missing {e.filename})")


if __name__ == "__main__":
    main()
