"""U11 analysis, exactly as in Plan_U11_Finetune_and_Answer_More.md. Usage: analysis.py <folder with pred_*.npz and u11_rows.csv> <output folder>"""
import sys, glob, os; H = os.environ.get('U11', '/home/claude/exp/u11'); sys.path.insert(0, os.environ.get('U11', '/home/claude/cxr_agent'))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from cxragent import FIVE
from cxragent.calibrate import limits_for_site, limits_by_group, limits_for_rows
from cxragent.agent import decide, decision_quality
from cxragent.metrics import macro_auc, patient_bootstrap
D, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); o = np.load(f'{H}/old_scores.npz', allow_pickle=False); NB = 2000 if 'quick' not in sys.argv else 50
R = pd.read_csv(f'{D}/u11_rows.csv', dtype=dict(patient=str, key=str)); NI, CI = [0, 1, 2, 3, 4], [14 + i for i in (8, 2, 6, 5, 10)]
def rows(src, keys):
    m = pd.Series(np.flatnonzero(R.src == src), index=R.key[R.src == src]); assert m.index.is_unique; return m.loc[keys].to_numpy()
nv, nt = rows(0, o['keyV']), rows(0, o['keyT']); c_ = rows(1, o['keyc']); cv, ct = c_[:len(o['Yv'])], c_[len(o['Yv']):]; iu = np.flatnonzero(R.src == 2)
assert (R.split.to_numpy()[nv] == 'val').all() and (R.split.to_numpy()[nt] == 'test').all() and (R.split.to_numpy()[cv] == 'val').all() and (R.split.to_numpy()[ct] == 'test').all()
S = {}
for f in sorted(glob.glob(f'{D}/pred_*.npz')):
    z = np.load(f); L = np.full((len(R), 28), np.nan, np.float32); L[z['idx']] = z['logits']; n = os.path.basename(f)[5:-4]
    ref = np.r_[nv, cv]; ref = ref[np.isfinite(L[ref, 0])]; st = lambda b: (L[:, b] - L[ref][:, b].mean(0)) / L[ref][:, b].std(0); S[n] = (st(NI) + st(CI)) / 2      # both output layers, standardised on validation images
    print(n, 'NIH val', round(macro_auc(o['Yn'], np.nan_to_num(S[n][nv])), 4), 'CheXpert val', round(macro_auc(o['Yv'], np.nan_to_num(S[n][cv])), 4), 'missing', int(np.isnan(S[n][np.r_[nv, nt, cv, ct, iu], 0]).sum()))
new = np.mean(list(S.values()), 0); new = np.nan_to_num(new)
# ---- weight, validation only
sd = np.r_[o['sV'], o['chex_val']].std(0); mu = np.r_[o['sV'], o['chex_val']].mean(0); old = lambda a: (a - mu) / sd
G = pd.DataFrame([(w, macro_auc(o['Yv'], (1 - w) * old(o['chex_val']) + w * new[cv]), macro_auc(o['Yn'], (1 - w) * old(o['sV']) + w * new[nv])) for w in np.round(np.arange(0, 1.01, .1), 1)], columns=['w', 'chexpert_val', 'nih_val']); G['mean'] = (G.chexpert_val + G.nih_val) / 2
w = float(G.loc[G['mean'].idxmax(), 'w']); print(G.round(4).to_string(index=False), '\nchosen weight', w); G.to_csv(f'{OUT}/u11_weight_validation.csv', index=False)
mix = lambda a, i: (1 - w) * old(a) + w * new[i]; sT, sTo, sTn = mix(o['s2'], nt), old(o['s2']), new[nt]; sV = mix(o['sV'], nv)
# ---- AUC tests
T = []
def test(name, y, p, a, b, c):
    q = lambda r: [macro_auc(y[r], x[r]) for x in (a, b, c)] + [macro_auc(y[r], c[r]) - macro_auc(y[r], a[r])]; e = q(np.arange(len(y))); ci = patient_bootstrap(p, q, NB)
    for k, v, l, h in zip(('two-hospital model', 'EVA-X alone', 'three encoders', 'three encoders minus two-hospital'), e, *ci): T.append(dict(data=name, model=k, value=v, lo=l, hi=h))
    for j, f in enumerate(FIVE): T.append(dict(data=name, model='three encoders minus two-hospital | ' + f, value=roc_auc_score(y[:, j], c[:, j]) - roc_auc_score(y[:, j], a[:, j]), lo=np.nan, hi=np.nan))
Y, P, V = o['YT'], o['PT'], o['VT']
for n, k in (('NIH, AP view (PRIMARY A)', V == 'AP'), ('NIH, PA view', V == 'PA'), ('NIH, all', V != '')): test(n, Y[k], P[k], sTo[k], sTn[k], sT[k])
test('CheXpert test', o['Yt'], o['pt'], old(o['chex_test']), new[ct], mix(o['chex_test'], ct))
if os.path.exists(f'{H}/indiana_old.npz'):
    q = np.load(f'{H}/indiana_old.npz'); i = rows(2, q['key']); test('Indiana', q['Y'], q['patient'], old(q['s']), new[i], mix(q['s'], i))
T = pd.DataFrame(T); T.to_csv(f'{OUT}/u11_auc.csv', index=False); print(T.round(4).to_string(index=False))
# ---- answering
def qual(y, d):
    a, n = d == 1, d == -1; r = decision_quality(y, d); return dict(answered=r['answered'], called_absent=1 - r['kept_sensitivity'], wrong=r['error_when_answered'], present_right=(a & (y == 1)).sum() / max(a.sum(), 1), all_five_answered=(d != 0).all(1).mean())
def draw(p, n, g): by = pd.Series(p).groupby(p).indices; return np.concatenate([by[k] for k in g.permutation(list(by))])[:n]
A = []; up = np.unique(P)
for t in range(20):
    c = np.isin(P, np.random.default_rng(1000 + t).choice(up, len(up) // 2, replace=False)); e = ~c; j = np.flatnonzero(c)[draw(P[c], 3000, np.random.default_rng(t))]; i = draw(o['Pv'], 3000, np.random.default_rng(t))
    for mn, st_, sv in (('two-hospital', sTo, old(o['sV'])), ('three encoders', sT, sV)):
        for miss in (.025, .05, .075, .1, .15, .2):
            for ln, yy, ss in (('same list', Y[j], st_[j]), ('training list', o['Yn'][i], sv[i])):
                lo, hi, _, _ = limits_for_site(yy, ss, miss); dd = decide(st_[e], lo, hi); r = dict(draw=t, model=mn, allowed=miss, limits=ln, **qual(Y[e], dd))
                for vw in ('AP', 'PA'): k = V[e] == vw; r.update({f'{a}_{vw}': b for a, b in qual(Y[e][k], dd[k]).items() if a in ('answered', 'called_absent', 'wrong')})
                A.append(r)
A = pd.DataFrame(A); A.to_csv(f'{OUT}/u11_answers.csv', index=False); print(A.drop(columns='draw').groupby(['allowed', 'limits', 'model']).mean().round(3).to_string())
# ---- one limit per view (added to the plan on 27 December, 02:50)
B = []
for t in range(20):
    c = np.isin(P, np.random.default_rng(1000 + t).choice(up, len(up) // 2, replace=False)); e = ~c; jj = np.flatnonzero(c)
    for mn, st_ in (('two-hospital', sTo), ('three encoders', sT)):
        for n in (3000, 6000):
            j = jj[draw(P[c], n, np.random.default_rng(t))]
            for miss in ((.05,) if n == 3000 else (.025, .05, .075, .1, .15, .2)):
                dd = decide(st_[e], *limits_for_rows(limits_by_group(Y[j], st_[j], V[j], miss), V[e], 5)); r = dict(draw=t, model=mn, n=n, allowed=miss, **qual(Y[e], dd))
                for vw in ('AP', 'PA'): k = V[e] == vw; r.update({f'{a}_{vw}': b for a, b in qual(Y[e][k], dd[k]).items() if a in ('answered', 'called_absent', 'wrong')})
                B.append(r)
B = pd.DataFrame(B); B.to_csv(f'{OUT}/u11_answers_per_view.csv', index=False); print(B.drop(columns='draw').groupby(['n', 'allowed', 'model']).mean().round(3).to_string())
q = B[(B.n == 6000) & (B.allowed == .05)].pivot(index='draw', columns='model', values='answered'); print('answered, three encoders minus two-hospital, 6,000 images per view rule: mean', round((q['three encoders'] - q['two-hospital']).mean(), 4), 'higher in', int((q['three encoders'] > q['two-hospital']).sum()), 'of 20')
np.savez(f'{OUT}/u11_scores_private.npz', sT=sT, new=new, w=w, mu=mu, sd=sd); print('OK')
