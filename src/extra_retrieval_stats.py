# %% Part 4b - Is the retrieval gain real? Paired statistics on the same 128 queries
# Plain English: for each test image we know the rank of the first correct disease for both systems.
# We compare the two systems image by image (a "paired" comparison) and ask how large the gain is and how sure we are.
# Nothing here changes any earlier result. It only reads the rankings made in Part 3.
from math import comb
from scipy.stats import t as _scipy_t

def _per_query(rankings, ids):
    """One row per scored test image: reciprocal rank and Hit@1, Hit@3, Hit@5, plus the patient id."""
    rows = []
    for i in ids:
        relevant = {CLASS_NAMES[j] for j in range(len(CLASS_NAMES)) if Y[i, j] == 1}
        if not relevant:
            continue                                         # same rule as Part 3: images with no target disease are left out
        ranking = rankings[i]
        positions = sorted(ranking.index(c) + 1 for c in relevant if c in ranking)
        rows.append({'image': int(i), 'patient': str(split_df['patient'].iloc[i]),
                     'rr': (1.0 / positions[0]) if positions else 0.0,
                     'hit1': float(bool(set(ranking[:1]) & relevant)),
                     'hit3': float(bool(set(ranking[:3]) & relevant)),
                     'hit5': float(bool(set(ranking[:5]) & relevant))})
    return pd.DataFrame(rows)

PQ_G = _per_query(GRAPH_RANKINGS, TEST)
PQ_A = _per_query(AGENT_RANKINGS, TEST)
assert len(PQ_G) == len(PQ_A) and (PQ_G['image'].values == PQ_A['image'].values).all()
assert abs(PQ_G['rr'].mean() - float(RETRIEVAL.loc[RETRIEVAL['variant'] == 'Graph', 'MRR'].iloc[0])) < 1e-9
assert abs(PQ_A['rr'].mean() - float(RETRIEVAL.loc[RETRIEVAL['variant'] == 'Agent evidence reranking', 'MRR'].iloc[0])) < 1e-9

def _exact_two_sided(b, c):
    """Exact McNemar test = exact binomial sign test with p = 0.5 on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n)

_rng = np.random.default_rng(SEED)
_patients = PQ_G['patient'].to_numpy()
_unique = np.unique(_patients)
_groups = [np.flatnonzero(_patients == p) for p in _unique]
N_BOOT, N_PERM = 20000, 100000

def _paired_summary(name, g, a):
    """Compare the agent with the graph-only system on the same images: mean gap, patient bootstrap range, permutation p-value and the counts of better, worse and tied images."""
    d = a - g                                                    # positive = the agent is better
    n = len(d)
    boot = np.empty(N_BOOT)
    for r in range(N_BOOT):                                     # resample PATIENTS, not images
        pick = _rng.integers(0, len(_groups), len(_groups))
        idx = np.concatenate([_groups[k] for k in pick])
        boot[r] = d[idx].mean()
    signs = _rng.choice([-1.0, 1.0], size=(N_PERM, n)) if n * N_PERM <= 2e7 else None
    if signs is None:
        signs = np.vstack([_rng.choice([-1.0, 1.0], size=(10000, n)) for _ in range(N_PERM // 10000)])
    perm = np.abs((signs * d).mean(axis=1))
    p_perm = float((np.sum(perm >= abs(d.mean()) - 1e-12) + 1) / (len(perm) + 1))
    se = d.std(ddof=1) / np.sqrt(n)
    t_crit = float(_scipy_t.ppf(0.975, n - 1))                   # 95% t value for n-1 degrees of freedom (1.979 when n = 128)
    return {'metric': name, 'n_queries': int(n), 'mean_graph': float(g.mean()), 'mean_agent': float(a.mean()),
            'mean_difference': float(d.mean()),
            'patient_bootstrap_95_low': float(np.percentile(boot, 2.5)), 'patient_bootstrap_95_high': float(np.percentile(boot, 97.5)),
            't_95_low': float(d.mean() - t_crit * se), 't_95_high': float(d.mean() + t_crit * se),
            'permutation_p_two_sided': p_perm,
            'agent_better': int((d > 0).sum()), 'graph_better': int((d < 0).sum()), 'tied': int((d == 0).sum()),
            'exact_mcnemar_p': _exact_two_sided(int((d > 0).sum()), int((d < 0).sum())) if name.startswith('Hit') else None}

RETRIEVAL_STATS = [_paired_summary('MRR', PQ_G['rr'].to_numpy(), PQ_A['rr'].to_numpy())]
for _k in ('hit1', 'hit3', 'hit5'):
    RETRIEVAL_STATS.append(_paired_summary('Hit@' + _k[-1], PQ_G[_k].to_numpy(), PQ_A[_k].to_numpy()))
RETRIEVAL_STATS_DF = pd.DataFrame(RETRIEVAL_STATS)
RETRIEVAL_STATS_DF.to_csv(RESULTS_DIR / 'retrieval_paired_stats.csv', index=False)
pd.concat([PQ_G.assign(system='Graph'), PQ_A.assign(system='Agent evidence reranking')]).to_csv(RESULTS_DIR / 'retrieval_per_query.csv', index=False)
write_json({'note': 'Paired comparison on the scored queries; primary metric MRR; other metrics are descriptive. Patient bootstrap resamples patients.',
            'bootstrap_reps': N_BOOT, 'permutation_reps': N_PERM, 'rows': RETRIEVAL_STATS}, RESULTS_DIR / 'retrieval_paired_stats.json')
print('PART 4b RETRIEVAL PAIRED STATISTICS (agent minus graph-only, same queries)')
print(RETRIEVAL_STATS_DF[['metric', 'n_queries', 'mean_graph', 'mean_agent', 'mean_difference', 'patient_bootstrap_95_low',
                          'patient_bootstrap_95_high', 'permutation_p_two_sided', 'agent_better', 'graph_better', 'tied',
                          'exact_mcnemar_p']].round(4).to_string(index=False))
