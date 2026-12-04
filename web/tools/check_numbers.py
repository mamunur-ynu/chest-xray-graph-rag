"""Check that the numbers on the website match the verified result files.

    python web/tools/check_numbers.py

It compares web/data/data.json with results/*.csv. It stops with an error if any value differs,
so a wrong number cannot reach the live site.
"""
import json, pathlib, sys
import pandas as pd

root = pathlib.Path(__file__).resolve().parents[2]
D = json.loads((root / 'web' / 'data' / 'data.json').read_text())
R = root / 'results'
bad, checked = [], 0

def same(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol

diag = pd.read_csv(R / 'diagnosis_metrics.csv')
for r in D['metrics']:
    m = diag[(diag.split == r['split']) & (diag.variant == r['variant']) & (diag['class'] == r['class'])]
    for col in ('AUC', 'F1', 'Precision', 'Recall'):
        checked += 1
        if m.empty or not same(m.iloc[0][col], r[col]):
            bad.append(('diagnosis', r['split'], r['variant'], r['class'], col))

ci = pd.read_csv(R / 'patient_bootstrap_ci.csv')
for r in D['ci']:
    m = ci[(ci.variant == r['variant']) & (ci.metric == r['metric'])]
    for col in ('low_95', 'high_95', 'paired_delta_low_95', 'paired_delta_high_95'):
        checked += 1
        if m.empty or not same(m.iloc[0][col], r[col]):
            bad.append(('ci', r['variant'], r['metric'], col))

ret = pd.read_csv(R / 'retrieval_metrics.csv')
for r in D['retrieval']:
    m = ret[ret.variant == r['variant']]
    for col in ('MRR', 'MAP', 'Hit@1', 'Hit@3', 'Hit@5'):
        checked += 1
        if m.empty or not same(m.iloc[0][col], r[col]):
            bad.append(('retrieval', r['variant'], col))

cfg = json.loads((R / 'config.json').read_text())
for k in ('seed', 'adapter_epoch', 'graph_alpha', 'agent_beta'):
    checked += 1
    if k in cfg and cfg[k] != D['config'][k]:
        bad.append(('config', k))

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from add_extras import extract
for key, val in extract().items():
    for k, v in (val.items() if key != 'retr_stats' else [(m + '.' + a, b) for m, d in val.items() for a, b in d.items()]):
        checked += 1
        got = D.get(key, {})
        got = got.get(k) if '.' not in str(k) else got.get(k.split('.')[0], {}).get(k.split('.')[1])
        if got is None or not same(got, v):
            bad.append((key, k))

print(f'checked {checked} values')
if bad:
    print('MISMATCH:', *bad[:20], sep='\n  ')
    sys.exit(1)
print('all website numbers match results/')
