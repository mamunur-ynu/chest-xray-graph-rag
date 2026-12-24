# U8 parts A and B (PreDeclared_Plan_U8_Fix_Weaknesses.md)
import sys; sys.path.insert(0,'/home/claude/cxr_agent')
import numpy as np,pandas as pd,torch; torch.set_num_threads(2)
from cxragent import data,FIVE
from cxragent.system import TwoEncoderModel
from cxragent.models import fit_head,sigmoid
from cxragent.agent import decide,decision_quality
from cxragent.calibrate import local_limits,local_probability
from cxragent.metrics import macro_auc,patient_bootstrap,ece
from evaluate import auc_table
OUT='/home/claude/results/'; K='/home/claude/exp/u8/'
d=data.load('/home/claude/exp/h','/home/claude/exp/feat','/home/claude/exp/u5'); m,ex=TwoEncoderModel.load('/home/claude/cxr_agent/model.npz')
rows=pd.read_csv(K+'u8_rows.csv'); med=np.load(K+'u8_medclip.npy').astype(np.float32); rad=np.load(K+'u8_raddino.npy').astype(np.float32)
ok=~rows.patient_in_test.to_numpy()&~np.isnan(med[:,0])&~np.isnan(rad[:,0]); rows,med,rad=rows[ok].reset_index(drop=True),med[ok],rad[ok]
assert not set(rows['Patient ID'].astype(str))&set(d.nih_patient)
Y=np.stack([rows['Finding Labels'].str.split('|').map(lambda v:n in v) for n in data.NIH_NAMES],1).astype(int); P=rows['Patient ID'].to_numpy()
print('NIH training images used',len(rows),'patients',len(set(P)),'positives',Y.sum(0))
s_loc,s_test=m.score(med,rad),m.score(d.nih_med,d.nih_rad)
# A
R=[]; g=np.random.default_rng(20261224); u=np.unique(P); by={p:i for p,i in rows.groupby('Patient ID').indices.items()}
def summary(low,high,a,b): D=decide(s_test,low,high); q=decision_quality(d.nih_Y,D); p=sigmoid(a*s_test+b); return {**q,'ece':np.mean([ece(d.nih_Y[:,j],p[:,j]) for j in range(5)]),'absent_off':int(np.isinf(low).sum())},D
q0,_=summary(ex['low'],ex['high'],ex['cal_slope'],ex['cal_intercept']); R.append(dict(n=0,draw=0,**q0)); keepD=None
for n in (100,300,1000,3000,10000):
    for t in range(20):
        idx=[]; c=0
        for p in g.permutation(u):
            idx.append(by[p]); c+=len(by[p])
            if c>=n: break
        i=np.concatenate(idx)[:n]; q,D=summary(*local_limits(Y[i],s_loc[i]),*local_probability(Y[i],s_loc[i])); R.append(dict(n=n,draw=t,**q))
        if n==3000 and t==0: keepD=D
R=pd.DataFrame(R); R.to_csv(OUT+'u8_calibration.csv',index=False); print(R.groupby('n')[['answered','kept_sensitivity','kept_specificity','error_when_answered','ece','absent_off']].agg(['mean','min','max']).round(3).to_string())
ci=patient_bootstrap(d.nih_patient,lambda r:list(decision_quality(d.nih_Y[r],keepD[r]).values()),500); print('n=3000, first draw, patient interval',dict(zip(decision_quality(d.nih_Y,keepD),ci.T.round(3).tolist())))
# B
hv=set(np.random.default_rng(1).choice(u,int(.1*len(u)),replace=False)); v=np.array([p in hv for p in P]); tm,tr=d.med[d.train],d.rad[d.train]; L=[]; H={}
for nm,X,t,Vx,Cx in (('med',med,tm,med[v],False),('rad',rad,tr,rad[v],True)):
    for l2 in (.01,.1,1,10):
        h=fit_head(X[~v],Y[~v],l2,t,Cx); a=macro_auc(Y[v],h.raw(Vx)); L.append((nm,l2,a)); print(L[-1],flush=True)
        if nm not in H or a>H[nm][0]: H[nm]=(a,l2,h)
nihs=lambda a,b:(H['med'][2].standard(a)+H['rad'][2].standard(b))/2
sv,nv=m.score(d.med[d.val],d.rad[d.val]),nihs(d.med[d.val],d.rad[d.val]); sn,nn=s_loc[v],nihs(med[v],rad[v]); G=[]
for w in np.round(np.arange(0,1.01,.1),1): G.append((w,macro_auc(d.Y[d.val],(1-w)*sv+w*nv),macro_auc(Y[v],(1-w)*sn+w*nn)))
G=pd.DataFrame(G,columns=['w','chexpert_val','nih_val']); G['mean']=(G.chexpert_val+G.nih_val)/2; w=G.loc[G['mean'].idxmax(),'w']; print(G.round(4).to_string(index=False),'chosen',w); G.to_csv(OUT+'u8_weight_validation.csv',index=False)
fin,two=s_test,(1-w)*s_test+w*nihs(d.nih_med,d.nih_rad); nt,ag=d.nih,d.nih['Patient Age']; T=[]
for nm,k in (('NIH, all',np.ones(len(nt),bool)),('NIH, AP view',(nt['View Position']=='AP').to_numpy()),('NIH, PA view',(nt['View Position']=='PA').to_numpy()),('NIH, age 65 to 100',ag.between(65,100).to_numpy())):
    T.append(auc_table(nm,d.nih_Y[k],d.nih_patient[k],{'U7 model':fin[k],'two-hospital model':two[k]},[('two-hospital model','U7 model')],500)); print(T[-1].round(4).to_string(index=False),flush=True)
c,cn=m.score(d.med[d.test],d.rad[d.test]),nihs(d.med[d.test],d.rad[d.test]); T.append(auc_table('CheXpert test',d.Y[d.test],d.patient[d.test],{'U7 model':c,'two-hospital model':(1-w)*c+w*cn},[('two-hospital model','U7 model')],2000)); print(T[-1].round(4).to_string(index=False)); pd.concat(T).to_csv(OUT+'u8_two_hospitals.csv',index=False)
np.savez(K+'nih_heads.npz',w=w,**{f'{k}|{a}':getattr(H[k][2],a) for k in H for a in ('W','b','centre','scale','mean','std') if getattr(H[k][2],a) is not None})
