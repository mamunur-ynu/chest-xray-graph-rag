"""Fit the agent to a new hospital with a small set of local labelled images. The model itself is not changed."""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression


def local_limits(y, s, miss=.05, false_alarm=.05):
    """Limits with a finite-sample correction: with few local positives they move to the safe side.
    If there are too few positives (or negatives) to promise the target, that answer is switched off."""
    low, high = np.full(s.shape[1], -np.inf), np.full(s.shape[1], np.inf)
    for j in range(s.shape[1]):
        pos, neg = np.sort(s[y[:, j] == 1, j]), np.sort(s[y[:, j] == 0, j])[::-1]
        k, m = int(np.floor(miss * (len(pos) + 1))), int(np.floor(false_alarm * (len(neg) + 1)))
        if k >= 1:
            low[j] = pos[k - 1]
        if m >= 1:
            high[j] = np.nextafter(neg[m - 1], np.inf)
    return low, np.maximum(high, low)


def local_probability(y, s):
    """One slope and one intercept per finding (0 slope and the base rate if a class is missing)."""
    a, b = np.zeros(s.shape[1]), np.zeros(s.shape[1])
    for j in range(s.shape[1]):
        n = y[:, j].sum()
        if 0 < n < len(y):
            m = LogisticRegression(C=1.0, max_iter=1000).fit(s[:, j:j + 1], y[:, j])
            a[j], b[j] = m.coef_[0, 0], m.intercept_[0]
        else:
            r = (n + .5) / (len(y) + 1)
            b[j] = np.log(r / (1 - r))
    return a, b


def limits_for_site(y, s, miss=.05, present_probability=.6):
    """The final rule. Absent: at most 5% of local positives are missed. Present: local probability of at least 0.6."""
    low, _ = local_limits(y, s, miss)
    a, b = local_probability(y, s)
    high = np.where(a > 0, (np.log(present_probability / (1 - present_probability)) - b) / np.where(a > 0, a, 1), np.inf)
    return low, np.maximum(high, low), a, b


def limits_by_group(y, s, group, miss=.05, present_probability=.6):
    """The final rule, set apart for each group of images, for example AP and PA views.
    One limit for all images keeps the promise only on average: at NIH it missed 11% of the positives on PA images and 4% on AP images.
    Returns {group name: (low, high)}. A finding with too few local positives in a group is never called absent there."""
    group = np.asarray(group)
    return {g: limits_for_site(y[group == g], s[group == g], miss, present_probability)[:2] for g in np.unique(group)}


def limits_for_rows(limits, group, n):
    """One row of limits per image, ready for decide(). An unknown group gets limits that always refer."""
    refer = (np.full(n, -np.inf), np.full(n, np.inf))
    rows = [limits.get(g, refer) for g in group]
    return np.array([r[0] for r in rows]).reshape(-1, n), np.array([r[1] for r in rows]).reshape(-1, n)


def limits_from_prior(y, s, slope, intercept, miss=.05, present_probability=.6, unlabelled=None, pull=(.3, 1.0)):
    """The rule for a new hospital with FEW labelled images (0 to about 1,000).
    slope, intercept: calibration of the source hospital, the starting point. Local labels only correct it; `pull` is how far
    (standard deviation of slope and intercept), chosen on NIH training images.
    unlabelled: scores of more local images without labels; they place the absent limit so that the expected share of missed positives is `miss`."""
    s = np.asarray(s, dtype=float)
    pool = s if unlabelled is None else np.asarray(unlabelled, dtype=float)
    n = len(slope)
    a, b, low, high = (np.zeros(n) for _ in range(4))
    cut = np.log(present_probability / (1 - present_probability))
    for j in range(n):
        def loss(t):
            z = t[0] * s[:, j] + t[1]
            r = 1 / (1 + np.exp(-z)) - y[:, j]
            da, db = (t[0] - slope[j]) / pull[0], (t[1] - intercept[j]) / pull[1]
            return (np.logaddexp(0, z) - y[:, j] * z).sum() + (da ** 2 + db ** 2) / 2, np.array([(r * s[:, j]).sum() + da / pull[0], r.sum() + db / pull[1]])
        a[j], b[j] = minimize(loss, [slope[j], intercept[j]], jac=True, method="L-BFGS-B").x if len(s) else (slope[j], intercept[j])
        a[j] = max(a[j], .05)
        t = np.sort(pool[:, j])
        p = 1 / (1 + np.exp(-(a[j] * t + b[j])))
        low[j] = t[np.searchsorted(np.cumsum(p) / p.sum(), miss)]
        high[j] = max((cut - b[j]) / a[j], low[j])
    return low, high, a, b
