# U9 parts A, B, D (PreDeclared_Plan_U9_Outside_Test.md). Runs in the session that defines M1, M2, few, meas, SRC etc.
K9='/home/claude/exp/u9/'
rep=pd.read_csv(K9+'u9_reports.csv'); fr=pd.read_csv(K9+'u9_rows.csv'); m9=np.load(K9+'u9_medclip.npy'); r9=np.load(K9+'u9_raddino.npy')
MESH={'Atelectasis':r'atelectas','Cardiomegaly':r'^cardiomegaly','Consolidation':r'^consolidation','Edema':r'^pulmonary edema','Pleural Effusion':r'^pleural effusion'}
terms=rep.set_index('uid').MeSH.fillna('').str.lower().str.split(';')
def code(ts,p): return int(any(re.search(p,t.strip()) for t in ts))
HC=pd.DataFrame({f:terms.map(lambda ts:code(ts,p)) for f,p in MESH.items()}); print('hand codes, reports',len(HC),HC.sum().to_dict())
okr=~np.isnan(m9[:,0])&fr.uid.isin(HC.index).to_numpy(); fr,m9,r9=fr[okr].reset_index(drop=True),m9[okr],r9[okr]
Y9=HC.loc[fr.uid,FIVE].to_numpy(); P9=fr.uid.astype(str).to_numpy(); print('frontal images',len(fr),'patients',fr.uid.nunique(),dict(zip(FIVE,Y9.sum(0))))
import torch
from cxragent.baseline import Baselines
from cxragent.reports import read_report,RULES
from cxragent import TWELVE
from cxragent.calibrate import limits_from_prior
from cxragent.metrics import average_precision_per_query
base9=Baselines('/home/claude/exp/h','/home/claude/exp/feat','/tmp/vr/adapter.pt')
S={'zero-shot':base9.zero_shot(m9),'old adapter':base9.adapter(m9),'U7 model':M1.score(m9,r9),'two-hospital model':M2.score(m9,r9)}
use=[j for j in range(5) if Y9[:,j].sum()>=10]; print('findings used in averages',[FIVE[j] for j in use]); keys=list(S)
fv=lambda r:(lambda t:None if any(x is None for x in t) else t+[t[3]-t[1],t[2]-t[1],t[3]-t[2],t[1]-t[0]])([macro_auc(Y9[r][:,use],S[k][r][:,use]) for k in keys])
pt=fv(np.arange(len(fr))); ci=patient_bootstrap(P9,fv,2000); TA=pd.DataFrame(dict(name=keys+['two-hospital minus old adapter','U7 minus old adapter','two-hospital minus U7','old adapter minus zero-shot'],value=pt,lo=ci[0],hi=ci[1])); print(TA.round(4).to_string(index=False))
pf=[]
for j in range(5):
    fj=lambda r,j=j:(lambda t:None if any(x is None for x in t) else t)([auc(Y9[r][:,j],S[k][r][:,j]) for k in keys]); p0=fj(np.arange(len(fr))); c0=patient_bootstrap(P9,fj,1000); pf+=[dict(finding=FIVE[j],positives=int(Y9[:,j].sum()),name=k,value=p0[i],lo=c0[0][i],hi=c0[1][i]) for i,k in enumerate(keys)]
pf=pd.DataFrame(pf); print(pf.pivot(index='finding',columns='name',values='value').round(3)); pd.concat([TA.assign(finding='mean'),pf]).to_csv(OUT+'u9_indiana_auc.csv',index=False)
# limits unchanged
def dq(Y,D):
    q=decision_quality(Y[:,use],D[:,use]); q['ppv']=((D==1)&(Y==1)).sum()/max((D==1).sum(),1); q['n_present']=int((D==1).sum()); return q
U=[]
for nm,s_,L in (('U7 model, old limits',S['U7 model'],(ex1['low'],ex1['high'])),('two-hospital, CheXpert limits',S['two-hospital model'],(ex2['chexpert_low'],ex2['chexpert_high'])),('two-hospital, NIH limits',S['two-hospital model'],(ex2['nih_low'],ex2['nih_high']))): U.append(dict(rule=nm,**dq(Y9,decide(s_,*L))))
print(pd.DataFrame(U).round(3).to_string(index=False)); pd.DataFrame(U).to_csv(OUT+'u9_indiana_unchanged_limits.csv',index=False)
# B on Indiana, by patient
s9=S['two-hospital model']; g=np.random.default_rng(20261224); Q9=[]; byp={p:i for p,i in fr.groupby('uid').indices.items()}; up=fr.uid.unique()
for n in (0,100,300,1000):
    for t in range(20 if n else 1):
        idx=[]; 
        for p in g.permutation(up):
            if len(idx)>=n: break
            idx+=list(byp[p])
        tr=np.array(idx[:n],int); rest=np.setdiff1d(np.arange(len(fr)),np.array(idx,int))
        for nm,L in ([('U8 rule',limits_for_site(Y9[tr],s9[tr]))] if n else [])+[('new rule',limits_from_prior(Y9[tr],s9[tr],ex2['nih_cal_slope'],ex2['nih_cal_intercept'],unlabelled=s9))]:
            q=dq(Y9[rest],decide(s9[rest],L[0],L[1])); q['ece']=np.mean([ece(Y9[rest][:,j],sigmoid(L[2][j]*s9[rest][:,j]+L[3][j])) for j in range(5)]); Q9.append(dict(n=n,draw=t,rule=nm,**q))
Q9=pd.DataFrame(Q9); Q9.to_csv(OUT+'u9_few_labels_indiana.csv',index=False); print(Q9.drop(columns='draw').groupby(['n','rule']).mean().round(3).to_string()); print(Q9[Q9.n==300].groupby('rule')[['answered','kept_sensitivity','error_when_answered']].agg(['min','max']).round(3).to_string())
# D word rules
RR=np.stack([read_report(a if isinstance(a,str) else '',b if isinstance(b,str) else '') for a,b in zip(rep.findings,rep.impression)]); hc=HC.loc[rep.uid].to_numpy(); has=(rep.findings.notna()|rep.impression.notna()).to_numpy(); W_=[]
for j,f in enumerate(FIVE):
    a=RR[has][:,TWELVE.index(f)]==1; b=hc[has][:,j]==1
    gg=np.random.default_rng(1); bt=[(lambda i:((a&b)[i].sum()/max(a[i].sum(),1),(a&b)[i].sum()/max(b[i].sum(),1)))(gg.integers(0,len(a),len(a))) for _ in range(1000)]; c=np.percentile(bt,[2.5,97.5],axis=0)
    W_.append(dict(finding=f,hand_yes=b.sum(),rule_yes=a.sum(),both=(a&b).sum(),precision=(a&b).sum()/a.sum(),p_lo=c[0,0],p_hi=c[1,0],recall=(a&b).sum()/b.sum(),r_lo=c[0,1],r_hi=c[1,1]))
W_=pd.DataFrame(W_); W_.to_csv(OUT+'u9_word_rules.csv',index=False); print(has.sum(),'reports'); print(W_.round(3).to_string(index=False))
# case retrieval on Indiana: 12 findings read from the Indiana reports by the same rules
L9=pd.DataFrame(RR,index=rep.uid).loc[fr.uid].to_numpy(); qy=L9.sum(1)>0; sc9,_=M1.cases(m9[qy]); fx=np.tile(d.mentions.mean(0),(qy.sum(),1)); a,b=average_precision_per_query(L9[qy],sc9),average_precision_per_query(L9[qy],fx); pq=P9[qy]
fr_=lambda r:[a[r].mean(),b[r].mean(),(a[r]-b[r]).mean()]; c=patient_bootstrap(pq,fr_,2000); RT=pd.DataFrame(dict(name=['cases','fixed list','cases minus fixed list'],value=fr_(np.arange(len(pq))),lo=c[0],hi=c[1])); RT.to_csv(OUT+'u9_indiana_retrieval.csv',index=False); print(int(qy.sum()),'queries'); print(RT.round(4).to_string(index=False))
