"""All result tables of the final model. Limits, thresholds and calibration come from model.npz (validation patients)."""
import argparse
import numpy as np
import pandas as pd
from cxragent import FIVE, TWELVE, data
from cxragent.agent import decide, decision_quality, limits
from cxragent.baseline import Baselines
from cxragent.metrics import average_precision_per_query, ece, macro_auc, patient_bootstrap
from cxragent.models import sigmoid
from cxragent.system import TwoEncoderModel


def with_ci(patients, fns, n):
    """fns: name -> function(rows). One shared bootstrap, so differences can be read from it too."""
    names, every = list(fns), np.arange(len(patients))

    def all_values(rows):
        v = [fns[k](rows) for k in names]
        return None if any(x is None for x in v) else v
    ci = patient_bootstrap(patients, all_values, n)
    return [{"name": k, "value": fns[k](every), "lo": ci[0][i], "hi": ci[1][i]} for i, k in enumerate(names)]


def auc_table(name, Y, patients, S, pairs, n):
    """Macro AUC of every model and of every difference, all from the same bootstrap draws."""
    keys = list(S)

    def values(rows):
        v = {k: macro_auc(Y[rows], S[k][rows]) for k in keys}
        if any(x is None for x in v.values()):
            return None
        return list(v.values()) + [v[x] - v[y] for x, y in pairs]
    point, ci = values(np.arange(len(patients))), patient_bootstrap(patients, values, n)
    names = keys + [f"{x} minus {y}" for x, y in pairs]
    return pd.DataFrame({"name": names, "value": point, "lo": ci[0], "hi": ci[1], "data": name})


def main(a):
    d = data.load(a.handover, a.features, a.u5)
    m, ex = TwoEncoderModel.load(a.model)
    small = TwoEncoderModel().fit(d)                        # the U5 model: labels of 3,320 images only
    base = Baselines(a.handover, a.features, a.adapter)
    Yv = d.Y[d.val]
    sets = {"CheXpert test": (d.Y[d.test], d.patient[d.test], d.med[d.test], d.rad[d.test], 2000),
            "NIH test list": (d.nih_Y, d.nih_patient, d.nih_med, d.nih_rad, 500)}
    sv = {"final": m.score(d.med[d.val], d.rad[d.val]), "adapter": base.adapter(d.med[d.val])}
    tables, decisions, clinic = [], [], []
    for name, (Y, P, med, rad, n) in sets.items():
        S = {"zero-shot": base.zero_shot(med), "adapter": base.adapter(med), **m.parts(med, rad), "U5 model": small.score(med, rad), "final": m.score(med, rad)}
        tables.append(auc_table(name, Y, P, S, [("final", "U5 model"), ("final", "adapter"), ("adapter", "zero-shot"), ("med_reports", "med_labels"), ("final", "med_reports")], n))
        print(tables[-1].round(4).to_string(index=False), flush=True)
        # answer or refer: same procedure for the old adapter and the final model
        shift = {"limits as they are": lambda s, ref: s}
        if name != "CheXpert test":
            shift["scores shifted to this data set"] = lambda s, ref: (s - s.mean(0)) / s.std(0) * ref.std(0) + ref.mean(0)
        for how, fn in shift.items():
            D = {k: decide(fn(S[k], sv[k]), *limits(Yv, sv[k])) for k in ("adapter", "final")}
            keys = ("answered", "kept_sensitivity", "kept_specificity", "error_when_answered")
            fns = {f"{k}|{q}": (lambda rows, k=k, q=q: decision_quality(Y[rows], D[k][rows])[q]) for k in D for q in keys}
            fns.update({f"final minus adapter|{q}": (lambda rows, q=q: decision_quality(Y[rows], D["final"][rows])[q] - decision_quality(Y[rows], D["adapter"][rows])[q]) for q in keys})
            decisions.append(pd.DataFrame(with_ci(P, fns, n)).assign(data=name, limits=how))
            print(decisions[-1].round(4).to_string(index=False), flush=True)
        # clinical-style numbers per finding
        s, prob = S["final"], sigmoid(ex["cal_slope"] * S["final"] + ex["cal_intercept"])
        for j, f in enumerate(FIVE):
            yes, y = s[:, j] >= ex["threshold"][j], Y[:, j] == 1
            fns = {"sensitivity": lambda r: yes[r][y[r]].mean() if y[r].any() else None, "specificity": lambda r: (~yes[r][~y[r]]).mean(),
                   "ppv": lambda r: y[r][yes[r]].mean() if yes[r].any() else None, "npv": lambda r: (~y[r][~yes[r]]).mean()}
            clinic += [{**c, "finding": f, "data": name, "prevalence": y.mean()} for c in with_ci(P, fns, min(n, 1000))]
        clinic.append({"name": "calibration error", "value": ece(Y, prob), "finding": "all five", "data": name})
        clinic.append({"name": "mean predicted minus observed", "value": prob.mean() - Y.mean(), "finding": "all five", "data": name})
    pd.concat(tables).to_csv(f"{a.out}/auc.csv", index=False)
    pd.concat(decisions).to_csv(f"{a.out}/answer_or_refer.csv", index=False)
    clinic = pd.DataFrame(clinic)
    clinic.to_csv(f"{a.out}/clinical.csv", index=False)
    print(clinic.round(3).to_string(index=False), flush=True)
    # subgroups on NIH
    s, Y, P, meta, rows = m.score(d.nih_med, d.nih_rad), d.nih_Y, d.nih_patient, d.nih, []
    age = meta["Patient Age"]
    groups = {"Women": meta["Patient Gender"] == "F", "Men": meta["Patient Gender"] == "M", "Age under 40": age < 40, "Age 40 to 64": age.between(40, 64),
              "Age 65 to 100": age.between(65, 100), "View PA (standing)": meta["View Position"] == "PA", "View AP (often in bed)": meta["View Position"] == "AP"}
    for g, mask in groups.items():
        i = np.flatnonzero(mask.to_numpy())
        r = with_ci(P[i], {"macro AUC": lambda k: macro_auc(Y[i][k], s[i][k])}, 500)[0]
        rows.append({"group": g, "images": len(i), "fewest positives": int(Y[i].sum(0).min()), **r})
    pd.DataFrame(rows).to_csv(f"{a.out}/subgroups_nih.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    # case retrieval, 12 diseases
    L = d.Y12[d.test]
    q = L.sum(1) > 0
    sc, _ = m.cases(d.med[d.test])
    fixed = np.tile(d.Y12[d.train].mean(0), (len(L), 1))
    A, B = average_precision_per_query(L, sc)[q], average_precision_per_query(L, fixed)[q]
    r = pd.DataFrame(with_ci(d.patient[d.test][q], {"cases": lambda k: A[k].mean(), "fixed list": lambda k: B[k].mean(), "cases minus fixed list": lambda k: (A[k] - B[k]).mean()}, 2000))
    r.to_csv(f"{a.out}/retrieval_map.csv", index=False)
    print(int(q.sum()), "queries\n", r.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("--handover", "--features", "--u5", "--adapter"):
        p.add_argument(n, required=True)
    p.add_argument("--model", default="model.npz")
    p.add_argument("--out", default="results")
    main(p.parse_args())
