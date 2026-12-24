"""Fit the final model. Every choice is made on the validation patients; no test image is used here."""
import argparse
import itertools
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from cxragent import data
from cxragent.agent import limits
from cxragent.metrics import macro_auc
from cxragent.models import fit_head
from cxragent.system import TwoEncoderModel

GRID = (.01, .1, 1, 10, 100)


def balanced_threshold(y, s):
    """Score with the highest sensitivity + specificity."""
    cut = np.unique(s)
    y = y == 1
    return float(cut[np.argmax([(s[y] >= c).mean() + (s[~y] < c).mean() for c in cut])])


def main(a):
    d = data.load(a.handover, a.features, a.u5, a.u7)
    Yv, tm, tr = d.Y[d.val], d.med[d.train], d.rad[d.train]
    rows, best = [], {}
    if a.u7:
        print("labelled training images", len(d.label_Y), "patients", d.label_patients, "positive share", d.label_Y.mean(0).round(3))
        for name, X, t, v, centred in (("med_labels", d.label_med, tm, d.med[d.val], False), ("rad_labels", d.label_rad, tr, d.rad[d.val], True)):
            for l2 in GRID:
                rows.append({"head": name, "l2": l2, "val_auc": macro_auc(Yv, fit_head(X, d.label_Y, l2, t, centred).raw(v))})
                print(rows[-1], flush=True)
            best[name] = max((r for r in rows if r["head"] == name), key=lambda r: r["val_auc"])["l2"]
        pd.DataFrame(rows).to_csv(f"{a.out}/l2_validation.csv", index=False)
    m = TwoEncoderModel().fit(d, best)
    parts = m.parts(d.med[d.val], d.rad[d.val])
    sub = [{"heads": "+".join(c), "n": len(c), "val_auc": macro_auc(Yv, np.mean([parts[k] for k in c], 0))} for n in range(1, 5) for c in itertools.combinations(parts, n)]
    sub = pd.DataFrame(sub).sort_values("val_auc", ascending=False)
    sub.to_csv(f"{a.out}/head_subsets_validation.csv", index=False)
    print(sub.round(4).to_string(index=False))
    m.use = sub.iloc[0]["heads"].split("+")
    s = m.score(d.med[d.val], d.rad[d.val])
    low, high = limits(Yv, s)
    cal = [LogisticRegression(C=1e6, max_iter=1000).fit(s[:, j:j + 1], Yv[:, j]) for j in range(5)]
    extra = dict(low=low, high=high, threshold=np.array([balanced_threshold(Yv[:, j], s[:, j]) for j in range(5)]),
                 cal_slope=np.array([c.coef_[0, 0] for c in cal]), cal_intercept=np.array([c.intercept_[0] for c in cal]))
    m.save(a.model, **extra)
    print(json.dumps({"heads used": m.use, "l2": best, "validation macro AUC": macro_auc(Yv, s)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("--handover", "--features", "--u5"):
        p.add_argument(n, required=True)
    p.add_argument("--u7")
    p.add_argument("--model", default="model.npz")
    p.add_argument("--out", default="results")
    main(p.parse_args())
