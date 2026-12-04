"""Statistical helpers: stratified bootstrap CIs, exact McNemar, and paired permutation tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 4000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> Dict[str, float]:
    """Simple percentile bootstrap CI over a 1D sequence of episode values."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan"), "n": 0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "std": std, "n": int(n)}


def stratified_bootstrap_ci(
    groups: Sequence[Sequence[float]],
    n_boot: int = 4000,
    alpha: float = 0.05,
    seed: int = 12345,
    resample_groups: bool = False,
) -> Dict[str, Any]:
    """
    Stratified / hierarchical bootstrap CI across groups (e.g., policy seeds x eval seeds).

    - When ``resample_groups=False`` (stratified within-group bootstrap): preserves group
      proportions while resampling episodes within each stratum.
    - When ``resample_groups=True`` (hierarchical cluster+within bootstrap): resamples
      top-level strata (policy seeds) with replacement AND episodes within each stratum,
      capturing both training-seed variance and episode variance.
    """
    arrs = [np.asarray(g, dtype=np.float64) for g in groups if len(g) > 0]
    if not arrs:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_groups": 0, "n_total": 0}
    all_vals = np.concatenate(arrs)
    mean = float(all_vals.mean())
    group_means = [float(a.mean()) for a in arrs]
    rng = np.random.default_rng(seed)
    k = len(arrs)
    boot = np.empty(n_boot, dtype=np.float64)
    if resample_groups and k > 1:
        g_idx = rng.integers(0, k, size=(n_boot, k))
        for b in range(n_boot):
            tot = 0.0
            cnt = 0
            for gi in g_idx[b]:
                a = arrs[gi]
                e_idx = rng.integers(0, len(a), size=len(a))
                tot += float(a[e_idx].sum())
                cnt += len(a)
            boot[b] = tot / max(1, cnt)
    else:
        # Vectorized within-stratum bootstrap
        weights = np.array([len(a) for a in arrs], dtype=np.float64)
        total_n = float(weights.sum())
        acc = np.zeros(n_boot, dtype=np.float64)
        for a in arrs:
            idx = rng.integers(0, len(a), size=(n_boot, len(a)))
            acc += a[idx].sum(axis=1)
        boot = acc / max(1.0, total_n)

    return {
        "mean": mean,
        "ci_low": float(np.quantile(boot, alpha / 2.0)),
        "ci_high": float(np.quantile(boot, 1.0 - alpha / 2.0)),
        "group_means": group_means,
        "group_std": float(np.std(group_means, ddof=1)) if len(group_means) > 1 else 0.0,
        "n_groups": int(k),
        "n_total": int(len(all_vals)),
    }


def exact_mcnemar(a: Sequence[int], b: Sequence[int]) -> Dict[str, Any]:
    """
    Two-sided exact McNemar test on paired binary outcomes (a vs b).

    Discordant pairs:
      n10 = count(a == 1 and b == 0)
      n01 = count(a == 0 and b == 1)
    """
    aa = np.asarray(a, dtype=np.int64)
    bb = np.asarray(b, dtype=np.int64)
    assert len(aa) == len(bb)
    n10 = int(np.sum((aa == 1) & (bb == 0)))
    n01 = int(np.sum((aa == 0) & (bb == 1)))
    n_disc = n10 + n01
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    diff = float(aa.mean() - bb.mean()) if len(aa) else 0.0
    return {
        "diff": diff,
        "mean_a": float(aa.mean()) if len(aa) else float("nan"),
        "mean_b": float(bb.mean()) if len(bb) else float("nan"),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n_discordant": n_disc,
        "n_pairs": int(len(aa)),
        "p_mcnemar": pval,
    }


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    n_perm: int = 10000,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Two-sided paired sign-flip permutation test + bootstrap CI on mean(a - b)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    assert len(aa) == len(bb)
    d = aa - bb
    n = len(d)
    if n == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_perm": 1.0, "n_pairs": 0}
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    # Paired sign-flip permutation
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs * d[None, :]).mean(axis=1)
    p_perm = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    # Paired bootstrap CI on diff
    b_idx = rng.integers(0, n, size=(4000, n))
    boot_d = d[b_idx].mean(axis=1)
    return {
        "diff": obs,
        "mean_a": float(aa.mean()),
        "mean_b": float(bb.mean()),
        "ci_low": float(np.quantile(boot_d, 0.025)),
        "ci_high": float(np.quantile(boot_d, 0.975)),
        "p_perm": p_perm,
        "n_pairs": int(n),
    }


def paired_binary_summary(a: Sequence[int], b: Sequence[int], seed: int = 12345) -> Dict[str, Any]:
    """Combined exact McNemar + paired bootstrap CI on mean(a - b)."""
    mc = exact_mcnemar(a, b)
    pm = paired_permutation_test(a, b, seed=seed)
    return {
        **mc,
        "ci_low": pm["ci_low"],
        "ci_high": pm["ci_high"],
        "p_perm": pm["p_perm"],
    }
