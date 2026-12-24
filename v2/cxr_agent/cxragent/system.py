"""The final model: linear heads on two frozen encoders, taught by CheXpert labels and by report text."""
import numpy as np
from .models import Head, fit_head
from .retrieve import CaseIndex

L2 = {"med_labels": .01, "med_reports": .01, "rad_labels": .1, "rad_reports": 1.0}      # chosen on validation


class TwoEncoderModel:
    weights = None      # optional: head name -> weight; without it the heads in `use` are averaged equally

    """Four heads: two encoders (MedCLIP, RAD-DINO) x two teachers (CheXpert labels, report text)."""

    def fit(self, d, l2=None, use=None):
        """d needs: med, rad, train, Y, report_med, report_rad, mentions, reports. Optional: label_med, label_rad, label_Y (a larger labelled set)."""
        l2 = {**L2, **(l2 or {})}
        tm, tr = d.med[d.train], d.rad[d.train]
        big = hasattr(d, "label_Y")
        lm, lr, ly = (d.label_med, d.label_rad, d.label_Y) if big else (tm, tr, d.Y[d.train])
        self.heads = {
            "med_labels": fit_head(lm, ly, l2["med_labels"], tm, False),
            "med_reports": fit_head(d.report_med, d.mentions, l2["med_reports"], tm, False),
            "rad_labels": fit_head(lr, ly, l2["rad_labels"], tr, True),
            "rad_reports": fit_head(d.report_rad, d.mentions, l2["rad_reports"], tr, True),
        }
        self.use = list(use or self.heads)
        self.index = CaseIndex(self.heads["med_reports"].raw(d.report_med), d.mentions, d.reports["study"].to_numpy())
        return self

    def parts(self, med, rad):
        """Standardised scores of each head for the five findings."""
        return {k: h.standard(med if k.startswith("med") else rad)[:, :5] for k, h in self.heads.items()}

    def score(self, med, rad):
        p = self.parts(med, rad)
        if self.weights:
            return sum(w * p[k] for k, w in self.weights.items())
        return np.mean([p[k] for k in self.use], axis=0)

    def cases(self, med, k=100):
        return self.index.evidence(self.heads["med_reports"].raw(med), k)

    def save(self, path, **extra):
        """Weights, the case index (numbers only, no report text) and any extra arrays."""
        out = {"use": np.array(self.use), "ix_spread": self.index.spread, "ix_space": self.index.space.astype(np.float32),
               "ix_mentions": self.index.mentions.astype(np.int8), "ix_studies": np.array(self.index.studies, dtype=str), **extra}
        if self.weights:
            out["w_names"], out["w_values"] = np.array(list(self.weights)), np.array(list(self.weights.values()))
        for k, h in self.heads.items():
            for n in ("W", "b", "centre", "scale", "mean", "std"):
                v = getattr(h, n)
                if v is not None:
                    out[f"{k}|{n}"] = v
        np.savez_compressed(path, **out)

    @classmethod
    def load(cls, path):
        """Returns the model and the extra arrays."""
        z = np.load(path, allow_pickle=False)
        m, names = cls(), sorted({k.split("|")[0] for k in z.files if "|" in k})
        m.heads = {}
        for k in names:
            h = Head(z[f"{k}|W"], z[f"{k}|b"], z[f"{k}|centre"] if f"{k}|centre" in z.files else None, z[f"{k}|scale"])
            h.mean, h.std = z[f"{k}|mean"], z[f"{k}|std"]
            m.heads[k] = h
        m.use = [str(u) for u in z["use"]]
        if "w_names" in z.files:
            m.weights = dict(zip(map(str, z["w_names"]), map(float, z["w_values"])))
        ix = CaseIndex.__new__(CaseIndex)
        ix.spread, ix.space, ix.mentions, ix.studies = z["ix_spread"], z["ix_space"], z["ix_mentions"].astype(np.float32), z["ix_studies"]
        ix.prior = ix.mentions.mean(0)
        m.index = ix
        return m, {k: z[k] for k in z.files if "|" not in k and not k.startswith(("ix_", "w_")) and k != "use"}
