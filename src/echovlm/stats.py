"""Statistical framework (Section 4.10, Appendix A.8).

The 1,061 SLAKE test questions come from only 96 images, so intervals and
paired tests are computed with images, not questions, as the resampling unit.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def clustered_bootstrap_ci(correct: np.ndarray, clusters: np.ndarray, n_boot: int = 10_000,
                           seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Resample images with replacement, keep all their questions, recompute accuracy."""
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, float)
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=correct)
    counts = np.bincount(inv)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    accs = sums[draws].sum(1) / counts[draws].sum(1)
    return tuple(np.percentile(accs, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def paired_contingency(a: np.ndarray, b: np.ndarray) -> dict:
    """a = EchoVLM correct, b = baseline correct."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return {"both": int((a & b).sum()), "a_only": int((a & ~b).sum()),
            "b_only": int((~a & b).sum()), "neither": int((~a & ~b).sum())}


def mcnemar(b: int, c: int) -> dict:
    """Continuity-corrected McNemar test, Eq. (13), and its exact binomial form."""
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = float(sps.chi2.sf(chi2, df=1))
    p_exact = float(sps.binomtest(b, b + c, 0.5).pvalue)
    return {"b": b, "c": c, "chi2": chi2, "p": p, "p_exact": p_exact, "odds_ratio": b / c}


def cluster_permutation_test(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_perm: int = 10_000,
                             seed: int = 42) -> float:
    """Swap the two systems' outcome vectors for a random subset of images."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    uniq, inv = np.unique(clusters, return_inverse=True)
    d = np.bincount(inv, weights=a - b)  # per-image sum of differences
    observed = abs(d.sum())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(uniq)))
    perm = np.abs((signs * d).sum(1))
    return float((perm >= observed - 1e-12).mean())


def paired_difference(a: np.ndarray, b: np.ndarray) -> dict:
    """Unclustered paired difference in accuracy with a normal-approximation 95% CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    m = d.mean()
    return {"diff": m, "se": se, "ci": (m - 1.96 * se, m + 1.96 * se)}


def design_effect(correct: np.ndarray, clusters: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> float:
    """Ratio of clustered-bootstrap variance to binomial variance."""
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, float)
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums, counts = np.bincount(inv, weights=correct), np.bincount(inv)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    accs = sums[draws].sum(1) / counts[draws].sum(1)
    p = correct.mean()
    return float(accs.var(ddof=1) / (p * (1 - p) / len(correct)))
