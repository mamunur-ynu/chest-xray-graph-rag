"""The agent: score the X-ray, answer only when the score is clear, show similar reported cases, and write down each step."""
import numpy as np
from . import FIVE, TWELVE
from .locate import HIT_RATE, to_picture
from .models import sigmoid
from .reports import affirming_sentence, sentences

def limits(y, s, sensitivity=.95, specificity=.95):
    """Two limits per finding, from validation: below low = absent, above high = present, between = refer."""
    low, high = np.zeros(s.shape[1]), np.zeros(s.shape[1])
    for j in range(s.shape[1]):
        pos, neg = np.sort(s[y[:, j] == 1, j]), np.sort(s[y[:, j] == 0, j])
        low[j] = pos[int(np.floor((1 - sensitivity) * len(pos)))]            # at most 5% of positives lie below
        high[j] = np.nextafter(neg[int(np.ceil(specificity * len(neg))) - 1], np.inf)   # at most 5% of negatives reach it
    high = np.maximum(high, low)
    return low, high


def decide(s, low, high):
    """-1 absent, 0 refer, 1 present."""
    return np.where(s < low, -1, np.where(s >= high, 1, 0))


def decision_quality(y, d):
    """Pooled over images, mean over findings. nan when a finding has no positive or no negative image."""
    y = np.asarray(y)
    pos, neg = (y == 1), (y == 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "answered": float((d != 0).mean()),
            "kept_sensitivity": float(((d != -1) & pos).sum(0).__truediv__(pos.sum(0)).mean()),
            "kept_specificity": float(((d != 1) & neg).sum(0).__truediv__(neg.sum(0)).mean()),
            "error_when_answered": float((((d == 1) & neg) | ((d == -1) & pos)).sum() / max((d != 0).sum(), 1)),
        }


class Agent:
    def __init__(self, model, low, high, calibration=None, reports=None, locator=None):
        """model: fitted TwoEncoderModel; calibration: (slope, intercept) per finding; reports: table with findings and impression;
        locator: shows where a finding is."""
        self.model, self.low, self.high, self.calibration, self.reports = model, low, high, calibration, reports
        self.locator = locator

    def _quotes(self, neighbours, disease, n):
        out = []
        if self.reports is None:
            return out
        for i in neighbours:
            r = self.reports.iloc[int(i)]
            s = affirming_sentence(sentences(f"{r['findings']} . {r['impression']}"), disease)
            if s:
                out.append({"study": r["study"], "sentence": s})
            if len(out) == n:
                break
        return out

    def run(self, med, rad, grid=None, size=None, quotes=2, k=100):
        """med, rad: feature vectors of ONE image; grid: its RAD-DINO grid, needed for the location;
        size: (width, height) of the picture, needed if it is not square. Returns the answer and a trace of every step."""
        med, rad = np.atleast_2d(med), np.atleast_2d(rad)
        trace = []
        if not (np.isfinite(med).all() and np.isfinite(rad).all()) or np.linalg.norm(med) < 1e-6 or np.linalg.norm(rad) < 1e-6:
            return {"status": "rejected", "reason": "image could not be read", "findings": [], "trace": ["input check: failed"]}
        trace.append("input check: ok")
        s = self.model.score(med, rad)[0]
        trace.append("classify: " + ", ".join(f"{f} {v:+.2f}" for f, v in zip(FIVE, s)))
        d = decide(s, self.low, self.high)
        trace.append("limits: " + ", ".join(f"{f} {['absent', 'refer', 'present'][x + 1]}" for f, x in zip(FIVE, d)))
        share, nb = self.model.cases(med, k)
        trace.append(f"retrieve: read {k} reports of similar patients")
        rows = []
        for j, f in enumerate(FIVE):
            base = float(self.model.index.prior[TWELVE.index(f)])
            row = {"finding": f, "answer": ["absent", "refer to a doctor", "present"][d[j] + 1], "score": float(s[j]),
                   "similar_cases_with_finding": float(share[0, TWELVE.index(f)]), "all_cases_with_finding": base, "notes": []}
            if self.calibration is not None:
                row["probability"] = float(sigmoid(self.calibration[0][j] * s[j] + self.calibration[1][j]))
            if d[j] == 1:
                row["quotes"] = self._quotes(nb[0], f, quotes)
                if self.locator is not None and grid is not None and f in self.locator.weights:
                    peak = self.locator.peak(grid, f)
                    if peak["sure"]:
                        row["location"] = to_picture(peak, size or (1, 1))
                        row["notes"].append(f"Location: {row['location']['from_left']:.0%} from the left edge of the picture, {row['location']['from_top']:.0%} from the top. "
                                            f"In tests such a point lay inside the radiologist's box in {HIT_RATE[f]:.0%} of images.")
                    else:
                        row["notes"].append("Location: not sure enough to show a place.")
            rows.append(row)
        trace.append("evidence: report sentences added for each finding answered present")
        return {"status": "ok", "findings": rows, "trace": trace, "warning": "Research system. Not for patients."}


def as_text(result):
    """Short plain-English answer."""
    if result["status"] != "ok":
        return f"No answer: {result['reason']}."
    out = []
    for r in result["findings"]:
        p = f", probability {r['probability']:.0%}" if "probability" in r else ""
        out.append(f"{r['finding']}: {r['answer'].upper()}{p}. {r['similar_cases_with_finding']:.0%} of similar reported cases have it (all cases: {r['all_cases_with_finding']:.0%}).")
        out += [f'   report {q["study"]}: "{q["sentence"]}"' for q in r.get("quotes", [])]
        out += [f"   {n}" for n in r["notes"]]
    return "\n".join(out + [result["warning"]])
