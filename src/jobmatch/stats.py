"""Paired significance testing over queries.

Each query is one experimental unit and both variants rank the same corpus for it,
so the comparison is paired: we test per-query differences, not two independent samples.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    ma, mb = a[idx].mean(1), b[idx].mean(1)
    diff = mb - ma
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(ma > 0, mb / ma - 1, np.nan)
    lift = lift[~np.isnan(lift)]
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(b.mean() - a.mean()),
        "diff_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "lift": float(b.mean() / a.mean() - 1) if a.mean() > 0 else None,
        "lift_ci95": [float(np.percentile(lift, 2.5)), float(np.percentile(lift, 97.5))],
    }


def sign_flip_permutation(a: np.ndarray, b: np.ndarray, n_perm: int = 100000, seed: int = 11) -> float:
    """Two-sided paired permutation test: randomly swap A/B labels within each query."""
    d = b - a
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((np.sum(null >= observed - 1e-12) + 1) / (n_perm + 1))


def compare(a: list[float], b: list[float]) -> dict:
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    out = paired_bootstrap(a_, b_)
    out["n_queries"] = len(a_)
    out["wins_b"] = int((b_ > a_).sum())
    out["wins_a"] = int((a_ > b_).sum())
    out["ties"] = int((a_ == b_).sum())
    out["p_permutation"] = sign_flip_permutation(a_, b_)
    nz = b_ - a_
    out["p_wilcoxon"] = float(sps.wilcoxon(nz[nz != 0]).pvalue) if np.any(nz != 0) else 1.0
    out["p_paired_t"] = float(sps.ttest_rel(b_, a_).pvalue) if np.any(nz != 0) else 1.0
    return out
