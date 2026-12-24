"""Find similar X-rays of other patients and count what their reports affirm."""
import numpy as np
from .models import unit


class CaseIndex:
    def __init__(self, scores, mentions, studies=None):
        """scores: disease scores of the database images; mentions: 0/1 table read from their reports."""
        self.spread = scores.std(0)
        self.space = unit(scores / self.spread)
        self.mentions = np.asarray(mentions, dtype=np.float32)
        self.prior = self.mentions.mean(0)
        self.studies = studies

    def neighbours(self, scores, k=100):
        sim = unit(scores / self.spread) @ self.space.T
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sim, top, 1), axis=1, kind="stable")
        return np.take_along_axis(top, order, 1)

    def evidence(self, scores, k=100):
        """Share of the k reports that affirm each disease (two prior reports added), and the neighbours."""
        nb = self.neighbours(scores, k)
        return (self.mentions[nb].sum(1) + 2 * self.prior) / (k + 2), nb
