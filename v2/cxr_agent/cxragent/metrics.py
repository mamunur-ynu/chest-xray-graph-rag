"""Scores used in every table."""
import numpy as np
from scipy.stats import rankdata


def auc(y, s):
    """Area under the ROC curve; ties count one half. None if only one class is present."""
    y = np.asarray(y).astype(bool)
    p, n = y.sum(), (~y).sum()
    if p == 0 or n == 0:
        return None
    return float((rankdata(s)[y].sum() - p * (p + 1) / 2) / (p * n))


def macro_auc(Y, S):
    v = [auc(Y[:, j], S[:, j]) for j in range(Y.shape[1])]
    return None if any(x is None for x in v) else float(np.mean(v))


def average_precision_per_query(L, P):
    """Average precision of the ranked disease list, one value per image that has a disease (others: nan)."""
    order = np.argsort(-P, axis=1, kind="stable")
    hit = np.take_along_axis(L, order, 1)
    prec = hit.cumsum(1) / np.arange(1, L.shape[1] + 1)
    with np.errstate(invalid="ignore"):
        return (prec * hit).sum(1) / np.where(hit.sum(1) > 0, hit.sum(1), np.nan)


def ece(y, p, bins=10):
    """Expected calibration error: gap between predicted and observed rate, averaged over equal-width bins."""
    y, p = np.ravel(y), np.ravel(p)
    k = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[k == b].mean() - y[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any()))


def patient_bootstrap(patients, fn, n=1000, seed=20261224):
    """95% interval of fn(row numbers) when whole patients are drawn again with replacement."""
    u, inv = np.unique(patients, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    start = np.searchsorted(inv[order], np.arange(len(u) + 1))
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        rows = np.concatenate([order[start[g]:start[g + 1]] for g in rng.integers(0, len(u), len(u))])
        v = fn(rows)
        if v is not None:
            out.append(v)
    return np.percentile(np.array(out, dtype=float), [2.5, 97.5], axis=0)
