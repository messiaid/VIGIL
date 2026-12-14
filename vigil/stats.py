"""10-seed paired statistics with Holm-Bonferroni correction (spec 4A, guardrail 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)


def binary_metrics(y, y_hat, score=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, y_hat, labels=[0, 1]).ravel()
    out = dict(macro_f1=f1_score(y, y_hat, average="macro", zero_division=0),
               fpr=fp / max(fp + tn, 1), fnr=fn / max(fn + tp, 1),
               fp=int(fp), fn=int(fn), tp=int(tp), tn=int(tn), total_errors=int(fp + fn))
    if score is not None and len(np.unique(y)) == 2:
        out["auc_roc"] = roc_auc_score(y, score)
        out["auc_pr"] = average_precision_score(y, score)
    return out


def per_class_recall_f1(y_class, y_hat_binary) -> pd.DataFrame:
    """Per attack class: recall = fraction flagged; for 'normal' recall = fraction not flagged.
    F1 is computed one-vs-rest on the binary decision restricted to {class, normal}."""
    rows = []
    yc = pd.Series(y_class).reset_index(drop=True)
    yh = pd.Series(y_hat_binary).reset_index(drop=True)
    normal = yc.str.lower().isin(["normal", "benign"])
    for c in sorted(yc.unique()):
        m = yc == c
        if normal[m].all():
            rows.append({"class": c, "support": int(m.sum()), "recall": float((yh[m] == 0).mean()), "f1": np.nan})
            continue
        sub = m | normal
        y_true = m[sub].astype(int).values
        p, r, f, _ = precision_recall_fscore_support(y_true, yh[sub].values, average="binary", zero_division=0)
        rows.append({"class": c, "support": int(m.sum()), "recall": r, "precision": p, "f1": f})
    return pd.DataFrame(rows)


def paired_significance_report(scores_a, scores_b, name_a, name_b):
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    assert len(a) == len(b) and len(a) >= 5, "Must use >=5 paired seeds (10 recommended)"
    if len(a) < 10:
        print(f"  note: {name_b} vs {name_a} uses {len(a)} seeds; Wilcoxon cannot reach p<0.05 with n<6, "
              "rely on the paired t-test")
    diff = b - a
    n = len(diff)
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1))
    se_d = sd_d / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_low, ci_high = mean_d - t_crit * se_d, mean_d + t_crit * se_d
    assert abs(((ci_low + ci_high) / 2.0) - mean_d) < 1e-12
    assert ci_low <= mean_d <= ci_high
    if sd_d == 0:
        t_stat, p_t = (0.0, 1.0) if mean_d == 0 else (np.inf, 0.0)
    else:
        t_stat, p_t = stats.ttest_rel(b, a)
    p_w = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return {"pair": f"{name_b} vs {name_a}", "n_seeds": int(n),
            "mean_a": float(a.mean()), "sd_a": float(a.std(ddof=1)),
            "mean_b": float(b.mean()), "sd_b": float(b.std(ddof=1)),
            "mean_diff_pp": mean_d * 100.0,
            "ci95_low_pp": ci_low * 100.0, "ci95_high_pp": ci_high * 100.0,
            "t_stat": float(t_stat), "p_ttest": float(p_t), "p_wilcoxon": float(p_w)}


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (same as statsmodels method='holm')."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def significance_table(results: pd.DataFrame, pairs, metric="macro_f1", scale=1.0) -> pd.DataFrame:
    """results: long table with columns [dataset, config, seed, <metric>].
    pairs: list of (dataset, config_a, config_b). One Holm family = all rows."""
    reports = []
    for ds, ca, cb in pairs:
        r = results[results.dataset == ds]
        a = r[r.config == ca].sort_values("seed")
        b = r[r.config == cb].sort_values("seed")
        assert list(a.seed) == list(b.seed), f"seed mismatch for {ds}: {ca} vs {cb}"
        rep = paired_significance_report(a[metric].values * scale, b[metric].values * scale, ca, cb)
        rep["dataset"], rep["metric"] = ds, metric
        reports.append(rep)
    out = pd.DataFrame(reports)
    out["p_holm"] = holm(out["p_ttest"].values)
    out["reject_0.05"] = out["p_holm"] < 0.05
    return out


def mean_sd_table(results: pd.DataFrame, metrics, by=("dataset", "config", "ablate_ports")) -> pd.DataFrame:
    g = results.groupby(list(by))[list(metrics)]
    m, s, n = g.mean(), g.std(ddof=1), g.size()
    out = m.copy()
    for c in metrics:
        out[c] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(m[c], s[c])]
    out["n_seeds"] = n
    return out.reset_index()
