"""Load the private data files. Nothing here may be published: labels, reports and features have their own licences."""
import numpy as np
import pandas as pd
from types import SimpleNamespace
from . import FIVE, TWELVE
from .reports import read_report

NIH_NAMES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion"]


def clean_labels(rows):
    """Empty = 0. Unsure (-1) = 1 for Atelectasis and Edema and 0 for the rest: the rule used since Part 1."""
    out = np.zeros((len(rows), 5), dtype=np.int8)
    for j, f in enumerate(FIVE):
        v = rows[f].fillna(0).to_numpy()
        out[:, j] = np.where(v == -1, 1 if f in ("Atelectasis", "Edema") else 0, v)
    return out


def load(handover, features, u5, u7=None):
    """handover: Part 1 folder; features: folder of the report-image features; u5, u7: outputs of the two feature notebooks."""
    d = SimpleNamespace()
    d.table = pd.read_csv(f"{handover}/splits.csv")
    d.patient = d.table["patient"].astype(str).to_numpy()
    split = d.table["split"].to_numpy()
    d.train, d.val, d.test = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
    d.Y, d.Y12 = d.table[FIVE].to_numpy(), d.table[TWELVE].to_numpy()
    d.no_finding = d.table["No Finding"].to_numpy()
    d.med = np.load(f"{handover}/image_embeddings.npz", allow_pickle=True)["embeddings"].astype(np.float32)
    d.rad = np.load(f"{u5}/u5_rad_chexpert.npz")["feat"][:, 768:].astype(np.float32)      # mean-patch half
    r = np.load(f"{features}/report_image_features.npz")
    rr = np.load(f"{u5}/u5_rad_reports.npz")
    assert (r["study"] == rr["study"]).all()
    d.reports = pd.read_csv(f"{handover}/reports.csv").fillna("").set_index("study").loc[r["study"]].reset_index()
    keep = ~d.reports["patient"].isin(set(d.patient[d.val]) | set(d.patient[d.test])).to_numpy()
    d.reports = d.reports[keep].reset_index(drop=True)
    d.report_med, d.report_rad = r["feat"][keep], rr["feat"][keep][:, 768:].astype(np.float32)
    d.mentions = np.stack([read_report(f, i) for f, i in zip(d.reports["findings"], d.reports["impression"])])
    d.nih = pd.read_csv(f"{u5}/nih_test_meta.csv")
    d.nih_med = np.load(f"{u5}/u5_medclip.npz")["nih"]
    d.nih_rad = np.load(f"{u5}/u5_rad_nih.npz")["feat"][:, 768:].astype(np.float32)
    d.nih_Y = np.stack([d.nih["Finding Labels"].str.split("|").map(lambda v: n in v) for n in NIH_NAMES], 1).astype(int)
    d.nih_patient = d.nih["Patient ID"].astype(str).to_numpy()
    if u7:
        rows = pd.read_csv(f"{u7}/u7_rows.csv")
        med, rad = np.load(f"{u7}/u7_medclip.npy"), np.load(f"{u7}/u7_raddino.npy")
        ok = ~rows["is_val_patient"].to_numpy() & ~np.isnan(med[:, 0]) & ~np.isnan(rad[:, 0])
        rows = rows[ok]
        assert not set(rows["patient"]) & (set(d.patient[d.val]) | set(d.patient[d.test])), "patient overlap"
        d.label_med, d.label_rad = med[ok].astype(np.float32), rad[ok].astype(np.float32)
        d.label_Y = clean_labels(rows)
        d.label_patients = rows["patient"].nunique()
    return d
