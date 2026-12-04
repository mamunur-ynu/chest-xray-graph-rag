# %% Part 4c - How sensitive is the retrieval gain to the two hand-set agent numbers?
# Plain English: the agent adds a bonus b when a finding supports a disease and a penalty p when something contradicts it.
# b = 0.1 and p = 0.2 are fixed numbers written in the code; nothing in the code tunes them. Here we try a small grid of other values
# and look at BOTH the validation images and the test images, so nobody has to trust one lucky choice.
# Nothing here changes an earlier result. The main numbers in Part 3 stay the same.
BONUS_GRID = (0.0, 0.05, 0.1, 0.2)
PENALTY_GRID = (0.0, 0.1, 0.2, 0.3)
PRIMARY = (0.1, 0.2)                                         # the values used in Part 3

def _agent_rankings(ids, bonus, penalty):
    """Rank the 12 diseases for each image in ids, using a given bonus and penalty. Returns a dict: image number -> ranking."""
    out = {}
    for i in ids:
        record = AGENT_RECORDS[i]['verification']
        def score(disease):
            """Retrieval score of one disease for this image with this bonus and penalty."""
            value = float(DISEASE_RETRIEVAL[i, all_diseases.index(disease)])
            if disease in CLASS_NAMES:
                if record['supporting_findings'][disease]:
                    value += bonus
                if record['counter_evidence'][disease]:
                    value -= penalty
            return value
        out[i] = sorted(all_diseases, key=lambda n: (-score(n), n))
    return out

_graph_val = retrieval_metrics({i: GRAPH_RANKINGS[i] for i in VAL}, VAL)
_graph_test = retrieval_metrics({i: GRAPH_RANKINGS[i] for i in TEST}, TEST)
sens_rows = []
for bonus in BONUS_GRID:
    for penalty in PENALTY_GRID:
        val_m = retrieval_metrics(_agent_rankings(VAL, bonus, penalty), VAL)
        test_m = retrieval_metrics(_agent_rankings(TEST, bonus, penalty), TEST)
        sens_rows.append({'bonus': bonus, 'penalty': penalty, 'is_primary': (bonus, penalty) == PRIMARY,
                          'val_queries': val_m['queries'], 'val_MRR': val_m['MRR'], 'val_gain_vs_graph': val_m['MRR'] - _graph_val['MRR'],
                          'test_queries': test_m['queries'], 'test_MRR': test_m['MRR'], 'test_gain_vs_graph': test_m['MRR'] - _graph_test['MRR']})
SENS = pd.DataFrame(sens_rows)
SENS.to_csv(RESULTS_DIR / 'retrieval_sensitivity.csv', index=False)

# Safety check: the primary row must equal the Part 3 result exactly.
_primary = SENS[SENS['is_primary']].iloc[0]
assert abs(_primary['test_MRR'] - float(RETRIEVAL.loc[RETRIEVAL['variant'] == 'Agent evidence reranking', 'MRR'].iloc[0])) < 1e-9

_best = SENS.loc[SENS['val_MRR'].idxmax()]                   # the best setting by VALIDATION (ties: first in the grid)
print('PART 4c SENSITIVITY OF THE AGENT RERANKING (MRR; gain = agent minus graph-only, same images)')
print('Graph only: validation MRR %.4f (%d queries) | test MRR %.4f (%d queries)' % (_graph_val['MRR'], _graph_val['queries'], _graph_test['MRR'], _graph_test['queries']))
print(SENS[['bonus', 'penalty', 'val_MRR', 'val_gain_vs_graph', 'test_MRR', 'test_gain_vs_graph']].round(4).to_string(index=False))
print('Primary (b=%.2f, p=%.2f): validation gain %+.4f | test gain %+.4f' % (PRIMARY[0], PRIMARY[1], _primary['val_gain_vs_graph'], _primary['test_gain_vs_graph']))
print('Best on validation (b=%.2f, p=%.2f): validation gain %+.4f | test gain %+.4f' % (_best['bonus'], _best['penalty'], _best['val_gain_vs_graph'], _best['test_gain_vs_graph']))
print('Grid settings with a test gain above 0: %d of %d | with a validation gain above 0: %d of %d' % (
    int((SENS['test_gain_vs_graph'] > 0).sum()), len(SENS), int((SENS['val_gain_vs_graph'] > 0).sum()), len(SENS)))
# How often does each agent check fire? (a penalty can only matter if "counter evidence" ever fires)
for _name, _ids in (('validation', VAL), ('test', TEST)):
    _flags = [AGENT_RECORDS[i]['verification'] for i in _ids]
    _support = sum(bool(v['supporting_findings'][c]) for v in _flags for c in CLASS_NAMES)
    _counter = sum(bool(v['counter_evidence'][c]) for v in _flags for c in CLASS_NAMES)
    print('Agent checks on %s images (%d images): support flags = %d, counter-evidence flags = %d' % (_name, len(_ids), _support, _counter))
if not SENS.groupby('bonus')['test_MRR'].nunique().gt(1).any():
    print('Note: for every bonus value the penalty changes nothing, because counter-evidence did not fire on these images.')
