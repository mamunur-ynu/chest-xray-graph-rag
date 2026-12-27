"""Share of answered questions against the allowed share of missed positives, with one limit per view.
Run inside v2/cxr_agent: python ../analysis/u11_tradeoff.py old_scores.npz out.csv"""
import numpy as np,pandas as pd,sys
from cxragent.calibrate import limits_by_group,limits_for_rows
from cxragent.agent import decide,decision_quality
o=np.load(sys.argv[1]); Y,P,V,s=o['YT'],o['PT'],o['VT'],o['s2']; up=np.unique(P)
def draw(p,n,g): by=pd.Series(p).groupby(p).indices; return np.concatenate([by[k] for k in g.permutation(list(by))])[:n]
T=[]
for t in range(20):
    c=np.isin(P,np.random.default_rng(1000+t).choice(up,len(up)//2,replace=False)); e=~c; jj=np.flatnonzero(c); j=jj[draw(P[c],6000,np.random.default_rng(t))]
    assert not set(P[j])&set(P[e])
    for m in(.025,.05,.075,.1,.15,.2):
        d=decide(s[e],*limits_for_rows(limits_by_group(Y[j],s[j],V[j],miss=m),V[e],5)); r=dict(draw=t,allowed=m)
        for nm,k in(('all',np.ones(e.sum(),bool)),('AP',V[e]=='AP'),('PA',V[e]=='PA')):
            q=decision_quality(Y[e][k],d[k]); r.update({'answered_'+nm:q['answered'],'called_absent_'+nm:1-q['kept_sensitivity'],'wrong_'+nm:q['error_when_answered']})
        T.append(r)
pd.DataFrame(T).to_csv(sys.argv[2],index=False)
