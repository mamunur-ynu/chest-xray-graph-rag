"""Tests on small made-up data, so they run without any private file."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from cxragent import FIVE, TWELVE
from cxragent import agent as ag, metrics as mt, models as md, reports as rp
from cxragent.retrieve import CaseIndex
from cxragent.system import TwoEncoderModel

rng = np.random.default_rng(0)


@pytest.mark.parametrize("text,disease,expected", [
    ("There is a small left pleural effusion.", "Pleural Effusion", 1),
    ("No pleural effusion or pneumothorax.", "Pleural Effusion", 0),
    ("No pleural effusion or pneumothorax.", "Pneumothorax", 0),
    ("Possible small pleural effusion.", "Pleural Effusion", 0),
    ("Bibasilar opacities, likely atelectasis.", "Atelectasis", 1),
    ("The heart is mildly enlarged.", "Cardiomegaly", 1),
    ("The heart is not enlarged.", "Cardiomegaly", 0),
    ("Small pericardial effusion.", "Pleural Effusion", 0),
    ("The mediastinum is not widened.", "Enlarged Cardiomediastinum", 0),
    ("Pulmonary edema has resolved.", "Edema", 0),
    ("Interval development of moderate pulmonary edema.", "Edema", 1),
    ("Lungs are clear without focal consolidation.", "Consolidation", 0),
])
def test_report_reader(text, disease, expected):
    assert rp.read_report(text)[TWELVE.index(disease)] == expected


def test_auc_and_ap_match_sklearn():
    y, s = rng.integers(0, 2, 200), np.round(rng.normal(size=200), 1)      # rounding makes ties
    assert mt.auc(y, s) == pytest.approx(roc_auc_score(y, s))
    L, P = rng.integers(0, 2, (30, 12)), rng.normal(size=(30, 12))
    L[0] = 0
    ap = mt.average_precision_per_query(L, P)
    assert np.isnan(ap[0])
    assert ap[1:] == pytest.approx([average_precision_score(a, b) if a.any() else np.nan for a, b in zip(L[1:], P[1:])], nan_ok=True)


def test_auc_single_class_is_none():
    assert mt.auc(np.zeros(5), np.arange(5)) is None


def test_bootstrap_keeps_patients_together():
    p = np.repeat(np.arange(10), 3)
    mt.patient_bootstrap(p, lambda r: float((np.bincount(p[r], minlength=10) % 3 == 0).all() or pytest.fail("patient split")), 50)


def test_fit_matches_sklearn():
    X = md.unit(rng.normal(size=(400, 8)))
    y = (X[:, 0] + .3 * rng.normal(size=400) > 0).astype(int)
    W, b = md.fit_linear(X, y[:, None], .5)
    ref = LogisticRegression(C=1.0, tol=1e-8, max_iter=5000).fit(X, y)
    assert W[:, 0] == pytest.approx(ref.coef_[0], abs=2e-2)


def test_limits_keep_their_promise():
    y, s = rng.integers(0, 2, (1000, 5)), rng.normal(size=(1000, 5))
    s = s + 1.5 * y
    low, high = ag.limits(y, s)
    q = ag.decision_quality(y, ag.decide(s, low, high))
    assert q["kept_sensitivity"] >= .95 and q["kept_specificity"] >= .95 and 0 < q["answered"] < 1


def test_retrieval_finds_itself_and_counts():
    sc, m = rng.normal(size=(300, 12)), rng.integers(0, 2, (300, 12))
    ix = CaseIndex(sc, m)
    ev, nb = ix.evidence(sc[:5], 10)
    assert (nb[:, 0] == np.arange(5)).all()
    assert ev[0] == pytest.approx((m[nb[0]].sum(0) + 2 * m.mean(0)) / 12, abs=1e-5)


class Toy:
    """Stand-in for the private data."""
    def __init__(self):
        n, k = 400, 300
        self.train = np.arange(300)
        z = rng.normal(size=(n, 12))
        self.Y12 = (z > .3).astype(int)
        self.Y = self.Y12[:, :5]
        A, B = rng.normal(size=(12, 40)), rng.normal(size=(12, 30))
        self.med, self.rad = z @ A, z @ B
        r = rng.normal(size=(k, 12))
        self.mentions = (r > .3).astype(np.int8)
        self.report_med, self.report_rad = r @ A, r @ B
        words = dict(zip(TWELVE, ["atelectasis", "cardiomegaly", "consolidation", "edema", "effusion", "widened mediastinum", "nodule", "opacity", "pneumonia", "pneumothorax", "pleural thickening", "fracture"]))
        self.reports = pd.DataFrame({"study": [f"s{i}" for i in range(k)], "impression": "", "findings": [". ".join(f"there is {words[d]}" for d, v in zip(TWELVE, m) if v) + "." for m in self.mentions]})


def test_agent_end_to_end():
    d = Toy()
    m = TwoEncoderModel().fit(d)
    s = m.score(d.med, d.rad)
    assert mt.macro_auc(d.Y[300:], s[300:]) > .9
    a = ag.Agent(m, *ag.limits(d.Y, s), reports=d.reports)
    r = a.run(d.med[350], d.rad[350])
    assert [f["finding"] for f in r["findings"]] == FIVE and len(r["trace"]) == 5
    for f in r["findings"]:
        if f["answer"] == "present":
            assert f["quotes"] and all(rp.read_report(q["sentence"])[TWELVE.index(f["finding"])] for q in f["quotes"])
    assert "Not for patients" in ag.as_text(r)


def test_agent_rejects_unreadable_image():
    d = Toy()
    a = ag.Agent(TwoEncoderModel().fit(d), np.zeros(5), np.ones(5))
    assert a.run(np.full(40, np.nan), d.rad[0])["status"] == "rejected"


def test_save_and_load_give_the_same_answers(tmp_path):
    d = Toy()
    m = TwoEncoderModel().fit(d)
    m.save(tmp_path / "m.npz", low=np.arange(5.))
    n, extra = TwoEncoderModel.load(tmp_path / "m.npz")
    assert n.score(d.med, d.rad) == pytest.approx(m.score(d.med, d.rad), abs=1e-5)
    assert n.cases(d.med[:3], 20)[0] == pytest.approx(m.cases(d.med[:3], 20)[0], abs=1e-6)
    assert extra["low"].tolist() == [0, 1, 2, 3, 4]


def test_label_cleaning_rule():
    from cxragent.data import clean_labels
    rows = pd.DataFrame({f: [1.0, 0.0, -1.0, np.nan] for f in FIVE})
    y = clean_labels(rows)
    assert y[:, FIVE.index("Edema")].tolist() == [1, 0, 1, 0] and y[:, FIVE.index("Consolidation")].tolist() == [1, 0, 0, 0]


def test_local_limits_promise_and_switch_off():
    from cxragent.calibrate import local_limits
    kept = []
    for _ in range(200):
        y = (rng.random((400, 1)) < .3).astype(int)
        s = rng.normal(size=(400, 1)) + y
        low, high = local_limits(y, s)
        t = rng.normal(size=20000) + 1
        kept.append((t >= low[0]).mean())
    assert .945 < np.mean(kept) < .97                              # average promise holds on new images
    y = np.zeros((50, 1), int)
    y[:5] = 1                                                     # 5 positives are too few for 95%
    assert local_limits(y, rng.normal(size=(50, 1)))[0][0] == -np.inf


def test_locator_finds_a_planted_spot(tmp_path):
    from cxragent.locate import Locator
    w = np.zeros(773, np.float32)
    w[0] = 5
    loc = Locator({"Atelectasis": w}, {"Atelectasis": -1.0}, np.zeros(768, np.float32), 1.0)
    loc.save(tmp_path / "l.npz")
    grid = np.zeros((12, 12, 768), np.float32)
    grid[9, 2, 0] = 1
    assert Locator.load(tmp_path / "l.npz").peak(grid, "Atelectasis") == {"from_left": 2.5 / 12, "from_top": 9.5 / 12, "sure": True}
    assert not Locator.load(tmp_path / "l.npz").peak(grid * 0, "Atelectasis")["sure"]


def test_weighted_heads_survive_saving(tmp_path):
    d = Toy()
    m = TwoEncoderModel().fit(d)
    m.weights = {"med_labels": .7, "rad_labels": .3}
    p = m.parts(d.med, d.rad)
    assert m.score(d.med, d.rad) == pytest.approx(.7 * p["med_labels"] + .3 * p["rad_labels"], abs=1e-6)
    m.save(tmp_path / "w.npz")
    assert TwoEncoderModel.load(tmp_path / "w.npz")[0].score(d.med, d.rad) == pytest.approx(m.score(d.med, d.rad), abs=1e-5)


def test_site_rule_keeps_sensitivity_and_precision():
    from cxragent.calibrate import limits_for_site
    y = (rng.random((3000, 1)) < .2).astype(int)
    s = rng.normal(size=(3000, 1)) + 2 * y
    low, high, a, b = limits_for_site(y, s)
    y2 = (rng.random((20000, 1)) < .2).astype(int)
    s2 = rng.normal(size=(20000, 1)) + 2 * y2
    assert (s2[y2 == 1] >= low[0]).mean() > .92 and y2[s2 >= high[0]].mean() > .6


def test_location_on_a_wide_picture():
    from cxragent.locate import to_picture
    assert to_picture({"from_left": 0.0, "from_top": .5}, (200, 100)) == {"from_left": .25, "from_top": .5}
    assert to_picture({"from_left": .3, "from_top": .6}, (100, 100)) == {"from_left": .3, "from_top": .6}


def test_few_labels_start_from_the_source_hospital():
    from cxragent.calibrate import limits_from_prior
    slope, icpt = np.array([2.0]), np.array([-3.5])
    p = lambda s: 1 / (1 + np.exp(-(2 * s - 3.5)))
    s = rng.normal(size=(4000, 1)) + .5
    y = (rng.random(s.shape) < p(s)).astype(int)
    _, _, a, b = limits_from_prior(y[:0], s[:0], slope, icpt, unlabelled=s)
    assert a[0] == 2.0 and b[0] == -3.5                        # no labels: nothing changes
    low, high, a, b = limits_from_prior(y[:200], s[:200], slope, np.array([-1.0]), unlabelled=s)
    assert b[0] < -2.2                                          # labels correct a wrong starting point
    assert (s[y == 1] >= low[0]).mean() > .9 and y[s >= high[0]].mean() > .55


def test_strict_edema_rule():
    from cxragent.reports import read_report
    from cxragent import TWELVE
    j = TWELVE.index("Edema")
    assert read_report("Mild vascular congestion.")[j] == 1
    assert read_report("Mild vascular congestion.", strict_edema=True)[j] == 0
    assert read_report("Mild pulmonary edema.", strict_edema=True)[j] == 1
    assert read_report("No pulmonary edema.", strict_edema=True)[j] == 0


def test_limits_by_group_keep_the_promise_in_each_group():
    import numpy as np
    from cxragent.agent import decide
    from cxragent.calibrate import limits_by_group, limits_for_rows, limits_for_site
    g = np.random.default_rng(0)
    n = 20000
    view = np.where(g.random(n) < .5, "AP", "PA")
    y = (g.random((n, 2)) < np.where(view == "AP", .3, .1)[:, None]).astype(int)
    s = g.normal(size=(n, 2)) + 1.5 * y + np.where(view == "AP", 1., 0.)[:, None]      # sicker AP patients get higher scores
    a, b = slice(0, n // 2), slice(n // 2, n)
    missed = lambda d, v: (d[view[b] == v] == -1)[y[b][view[b] == v] == 1].mean()
    low, high = limits_for_rows(limits_by_group(y[a], s[a], view[a]), view[b], 2)
    one = limits_for_site(y[a], s[a])
    assert max(missed(decide(s[b], low, high), v) for v in ("AP", "PA")) < .07
    assert missed(decide(s[b], one[0], one[1]), "PA") > .07
    low, high = limits_for_rows({}, ["LL"], 2)
    assert (decide(s[:1], low, high) == 0).all()
