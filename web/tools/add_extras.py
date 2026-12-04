"""Add the Part 4 / 4b / 4c summary numbers to web/data/data.json, read from results/ files.

    python web/tools/add_extras.py

Run it after the main data file is built. check_numbers.py then re-reads the same result files
and fails if the website copy differs.
"""
import json, pathlib, re
import pandas as pd

root = pathlib.Path(__file__).resolve().parents[2]
R = root / 'results'
path = root / 'web' / 'data' / 'data.json'


def extract():
    """Read the summary numbers from results/ and return them as a dict."""
    D = {}

    alg = pd.read_csv(R / 'extra_algorithm_comparison_kaggle_v18.csv')
    lin = alg[alg.model == 'Linear probe'].iloc[0]
    ada = alg[alg.model.str.startswith('Residual adapter')].iloc[0]
    gap = re.search(r'adapter - linear probe \| ([+-]?[\d.]+) \| ([+-]?[\d.]+) to ([+-]?[\d.]+)',
                    (R / 'part4_bootstrap_kaggle_v23_printed.md').read_text())
    D['probe'] = {'linear_auc': float(lin.test_macro_AUC), 'adapter_auc': float(ada.test_macro_AUC),
                  'linear_params': int(lin.params), 'adapter_params': int(ada.params),
                  'gap': float(gap.group(1)), 'gap_low': float(gap.group(2)), 'gap_high': float(gap.group(3))}

    st = pd.read_csv(R / 'retrieval_paired_stats_kaggle_v20.csv').set_index('metric')
    D['retr_stats'] = {m: {k: float(st.loc[m, k]) for k in ('mean_difference', 'patient_bootstrap_95_low',
                           'patient_bootstrap_95_high', 'permutation_p_two_sided', 'agent_better', 'graph_better', 'tied')}
                       for m in ('MRR', 'Hit@1', 'Hit@3', 'Hit@5')}

    c4 = (R / 'part4c_sensitivity_kaggle_v23_printed.md').read_text()
    fl = re.search(r'support flags (\d+) \((\d+) validation images\) and (\d+) \((\d+) test images\)\. \*\*Counter-evidence flags: (\d+) on both', c4)
    row = re.search(r'\| 0\.10 \| any \(0\.0-0\.3\) \| [\d.]+ \| \+([\d.]+) \| [\d.]+ \| \+([\d.]+) \|', c4)
    nq = re.search(r'validation MRR [\d.]+ \((\d+) queries\)', c4)
    D['sens'] = {'val_gain': float(row.group(1)), 'test_gain': float(row.group(2)), 'val_queries': int(nq.group(1))}
    D['agent_flags'] = {'support_val': int(fl.group(1)), 'n_val': int(fl.group(2)), 'support_test': int(fl.group(3)),
                        'n_test': int(fl.group(4)), 'counter': int(fl.group(5))}

    sc = (R / 'graph_spot_check.md').read_text()
    n = re.search(r'Checked (\d+) of the (\d+) relations', sc); v = re.search(r'Result: (\d+) supported, (\d+) partly supported, (\d+) overstated, (\d+) case-level only', sc)
    D['spot_check'] = {'checked': int(n.group(1)), 'total': int(n.group(2)), 'supported': int(v.group(1)), 'partly': int(v.group(2)),
                       'overstated': int(v.group(3)), 'case_level': int(v.group(4))}
    return D


if __name__ == '__main__':
    D = json.loads(path.read_text())
    D.update(extract())
    path.write_text(json.dumps(D, separators=(',', ':')))
    print('added probe, retr_stats, agent_flags, spot_check')
