"""Recompute the main numbers of the report from the saved result files.
It needs only Python itself: no extra packages, no internet, no X-ray images.
Run:  python check_results.py"""
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
all_ok = True


def rows(*path):
    with open(os.path.join(HERE, *path), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def auc(labels, scores):
    """Area under the ROC curve from ranks. Ties get the mean rank."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank, i = [0.0] * len(scores), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(labels)
    neg = len(labels) - pos
    return (sum(r for r, y in zip(rank, labels) if y) - pos * (pos + 1) / 2) / (pos * neg)


def show(name, value, report):
    global all_ok
    ok = abs(value - report) < 0.0006
    all_ok = all_ok and ok
    print(("  OK    " if ok else "  CHECK ") + name.ljust(46) + f"{value:.3f}   (report: {report:.3f})")


csv.field_size_limit(10**7)
test = rows("results", "test_predictions.csv")
truth = [json.loads(r["ground_truth_evaluation_only"]) for r in test]
print(f"\nFirst system, recomputed from {len(test)} saved test predictions")
for title, column, report in [("Frozen MedCLIP, macro AUC", "MedCLIP (selected Part 1)_scores", 0.743),
                              ("With the adapter, macro AUC", "MedCLIP + Adapter_scores", 0.856)]:
    scores = [json.loads(r[column]) for r in test]
    each = [auc([t[f] for t in truth], [s[f] for s in scores]) for f in FINDINGS]
    show(title, sum(each) / 5, report)

SECOND = [
    ('CheXpert test, final model', ("v2","cxr_agent","results","auc.csv"), {'name': 'final', 'data': 'CheXpert test'}, 'value', 0.887),
    ('NIH test list, final model', ("v2","cxr_agent","results","auc.csv"), {'name': 'final', 'data': 'NIH test list'}, 'value', 0.811),
    ('Indiana, first system', ("v2","cxr_agent","results","u9_indiana_auc.csv"), {'name': 'old adapter', 'finding': 'mean'}, 'value', 0.921),
    ('Indiana, two-hospital model', ("v2","cxr_agent","results","u9_indiana_auc.csv"), {'name': 'two-hospital model', 'finding': 'mean'}, 'value', 0.935),
    ('Heat map finds Atelectasis (share of images)', ("v2","cxr_agent","results","u8_boxmaps.csv"), {'map': 'content+place', 'finding': 'Atelectasis'}, 'hit', 0.544),
]
print("\nSecond system, read from the saved result tables")
for name, path, where, column, report in SECOND:
    hit = [r for r in rows(*path) if all(r[k] == v for k, v in where.items())]
    show(name, float(hit[0][column]), report)

print("\nAll numbers agree with the report.\n" if all_ok else "\nPlease look at the lines marked CHECK.\n")
