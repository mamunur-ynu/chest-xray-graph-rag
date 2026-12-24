"""U9: cells in the order they ran, in one session. u9_indiana.py ran before the last cell."""

import sys,numpy as np,pandas as pd,torch,time; torch.set_num_threads(2); sys.path.insert(0,'/home/claude/cxr_agent')
from scipy.optimize import minimize
from cxragent import data,FIVE
from cxragent.system import TwoEncoderModel
from cxragent.models import sigmoid,fit_head
from cxragent.agent import decide,decision_quality
from cxragent.calibrate import limits_for_site
from cxragent.metrics import macro_auc,patient_bootstrap,ece,auc
K='/home/claude/exp/u8/'
d=data.load('/home/claude/exp/h','/home/claude/exp/feat','/home/claude/exp/u5')
M1,ex1=TwoEncoderModel.load('/home/claude/cxr_agent/model.npz'); M2,ex2=TwoEncoderModel.load('/home/claude/cxr_agent/model_two_hospitals.npz')
rows=pd.read_csv(K+'u8_rows.csv'); med=np.load(K+'u8_medclip.npy').astype(np.float32); rad=np.load(K+'u8_raddino.npy').astype(np.float32)
ok=~rows.patient_in_test.to_numpy()&~np.isnan(med[:,0])&~np.isnan(rad[:,0]); rows,med,rad=rows[ok].reset_index(drop=True),med[ok],rad[ok]
Yt=np.stack([rows['Finding Labels'].str.split('|').map(lambda v:n in v) for n in data.NIH_NAMES],1).astype(int); P=rows['Patient ID'].to_numpy()
u=np.unique(P); hv=set(np.random.default_rng(1).choice(u,int(.1*len(u)),replace=False)); v=np.array([p in hv for p in P])
S1=M1.score(med,rad)      # U7 model never saw NIH labels: NIH training images are a new hospital for it
sc=M1.score(d.med[d.val],d.rad[d.val]); Yc=d.Y[d.val]
def cal_fit(y,s,a0,b0,ka,kb):
    """Slope and intercept; Gaussian pull towards the source values, sd ka and kb."""
    f=lambda t:(np.logaddexp(0,t[0]*s+t[1])-y*(t[0]*s+t[1])).sum()+((t[0]-a0)/ka)**2/2+((t[1]-b0)/kb)**2/2
    g=lambda t:(lambda r:np.array([(r*s).sum()+(t[0]-a0)/ka**2,r.sum()+(t[1]-b0)/kb**2]))(sigmoid(t[0]*s+t[1])-y)
    return minimize(f,[a0,b0],jac=g,method='L-BFGS-B').x
SRC=np.array([cal_fit(Yc[:,j],sc[:,j],1,0,1e3,1e3) for j in range(5)])
def few(y,s,ka,kb,miss=.05,present=.6,unl=None):
    """y,s: labelled local; unl: scores of local images (labels not needed)."""
    a,b,lo,hi=[np.zeros(5) for _ in range(4)]; unl=s if unl is None else unl
    for j in range(5):
        a[j],b[j]=cal_fit(y[:,j],s[:,j],*SRC[j],ka,kb) if len(y) else SRC[j]; a[j]=max(a[j],.05)
        t=np.sort(unl[:,j]); p=sigmoid(a[j]*t+b[j]); c=np.cumsum(p)/p.sum(); k=np.searchsorted(c,miss); lo[j]=t[k]
        hi[j]=max((np.log(present/(1-present))-b[j])/a[j],lo[j])
    return lo,hi,a,b
Yn,Sn=Yt[v],S1[v]; pn=P[v]; print('NIH validation',len(Yn),Yn.sum(0),flush=True)
Q=[]; g=np.random.default_rng(7); grid=[(ka,kb) for ka in (.1,.3,1) for kb in (.5,1,3)]
for n in (0,100,300,1000,3000):
    for t in range(12 if n else 1):
        pp=g.permutation(np.unique(pn)); rank=dict(zip(pp,range(len(pp)))); o=np.argsort([rank[p] for p in pn],kind='stable'); tr=o[:n]; rest=np.setdiff1d(np.arange(len(pn)),np.flatnonzero(np.isin(pn,pn[tr])))
        def add(nm,L): 
            q=decision_quality(Yn[rest],decide(Sn[rest],L[0],L[1])); D=decide(Sn[rest],L[0],L[1]); q['ppv']=(((D==1)&(Yn[rest]==1)).sum()/max((D==1).sum(),1)); q['ece']=np.mean([ece(Yn[rest][:,j],sigmoid(L[2][j]*Sn[rest][:,j]+L[3][j])) for j in range(5)]); Q.append(dict(n=n,rule=nm,**q))
        if n: add('U8 rule',limits_for_site(Yn[tr],Sn[tr]))
        for ka,kb in grid if n else [(1,1)]: add(f'prior {ka},{kb}',few(Yn[tr],Sn[tr],ka,kb,unl=Sn))
Q=pd.DataFrame(Q); print(Q.groupby(['n','rule']).mean().round(3).to_string())


# %%

OUT='/home/claude/results/'
# B, NIH test list: U7 model, source = CheXpert validation, prior strength 0.3 / 1 fixed on NIH validation. Local images from NIH validation patients.
KA,KB=.3,1; St=M1.score(d.nih_med,d.nih_rad); R=[]; g=np.random.default_rng(20261224); keep={}
def meas(Y,S,L):
    D=decide(S,L[0],L[1]); q=decision_quality(Y,D); q['ppv']=((D==1)&(Y==1)).sum()/max((D==1).sum(),1); q['ece']=np.mean([ece(Y[:,j],sigmoid(L[2][j]*S[:,j]+L[3][j])) for j in range(5)]); return q,D
for n in (0,100,300,1000,3000):
    for t in range(20 if n else 1):
        pp=g.permutation(np.unique(pn)); rank=dict(zip(pp,range(len(pp)))); tr=np.argsort([rank[p] for p in pn],kind='stable')[:n]
        for nm,L in ([('U8 rule',limits_for_site(Yn[tr],Sn[tr]))] if n else [])+[('new rule',few(Yn[tr],Sn[tr],KA,KB,unl=Sn))]:
            q,D=meas(d.nih_Y,St,L); R.append(dict(n=n,draw=t,rule=nm,**q)); keep[n,t,nm]=D
R=pd.DataFrame(R); R.to_csv(OUT+'u9_few_labels_nih.csv',index=False); print(R.drop(columns='draw').groupby(['n','rule']).agg(['mean','min','max']).round(3).to_string(),flush=True)
# C, AP heads: view-specific heads on AP training images of both hospitals, judged on validation only
t0=time.time(); d7=pd.read_csv('/home/claude/exp/u7/u7_rows.csv'); m7,r7=[np.load(f'/home/claude/exp/u7/u7_{k}.npy') for k in ('medclip','raddino')]
ap7=((d7['AP/PA']=='AP')&~d7.is_val_patient&~d7.patient.isin(set(d.patient[d.test]))).to_numpy()&~np.isnan(m7[:,0])&~np.isnan(r7[:,0])
apn=(rows['View Position']=='AP').to_numpy(); print('AP training images CheXpert',ap7.sum(),'NIH',(apn&~v).sum(),'NIH validation AP',(apn&v).sum())
Y7=data.clean_labels(d7[ap7]); X={'med':(m7[ap7].astype(np.float32),med),'rad':(r7[ap7].astype(np.float32),rad)}; del m7,r7
tab=d.table; print([c for c in tab.columns if 'P' in c][:8]); S2v=M2.score(med[v&apn],rad[v&apn]); base=macro_auc(Yt[v&apn],S2v); print('two-hospital model, NIH validation AP',round(base,4))
AP={}
for k,cen in (('med',False),('rad',True)):
    for src in ('nih','both'):
        for l2 in (.1,1,10):
            a=X[k][1][apn&~v]; y=Yt[apn&~v]
            if src=='both': a=np.concatenate([a,X[k][0]]); y=np.concatenate([y,Y7])
            h=fit_head(a,y,l2,a[:20000],cen); q=macro_auc(Yt[v&apn],h.raw(X[k][1][v&apn])); print(k,src,l2,round(q,4),round(time.time()-t0),flush=True)
            if k not in AP or q>AP[k][0]: AP[k]=(q,h,src,l2)
apS=lambda a,b:(AP['med'][1].standard(a)+AP['rad'][1].standard(b))/2
z=apS(med[v&apn],rad[v&apn]); W=[(w,round(macro_auc(Yt[v&apn],(1-w)*S2v+w*z),4)) for w in np.round(np.arange(0,1.01,.1),1)]; print(W)


# %%

import torch.nn as nn, gc
print('AP heads chosen',{k:(round(q[0],4),q[2],q[3]) for k,q in AP.items()},W); X=None; gc.collect()
from cxragent.models import unit
m7,r7=[np.load(f'/home/claude/exp/u7/u7_{k}.npy',mmap_mode='r') for k in ('medclip','raddino')]
i7=np.flatnonzero((~d7.is_val_patient&~d7.patient.isin(set(d.patient[d.test]))).to_numpy()&~np.isnan(m7[:,0])&~np.isnan(r7[:,0])); assert not set(d7.patient.iloc[i7])&(set(d.patient[d.val])|set(d.patient[d.test]))
hm=M2.heads['med_labels']; cm=unit(d.med[d.train]).mean(0); sm=np.sqrt(((unit(d.med[d.train])-cm)**2).sum(1).mean()); cr=unit(d.rad[d.train]).mean(0); sr=np.sqrt(((unit(d.rad[d.train])-cr)**2).sum(1).mean())
F=lambda a,b:np.concatenate([(unit(a)-cm)/sm*np.sqrt(512),(unit(b)-cr)/sr*np.sqrt(768)],1).astype(np.float32)
def block(a,b): return np.concatenate([F(np.asarray(a[k:k+20000],np.float32),np.asarray(b[k:k+20000],np.float32)).astype(np.float16) for k in range(0,len(a),20000)])
A=block(m7[i7],r7[i7]); B=block(med[~v],rad[~v]); XX=torch.from_numpy(np.concatenate([A,B])); dom=torch.from_numpy(np.r_[np.zeros(len(A)),np.ones(len(B))]).bool(); YY=torch.from_numpy(np.concatenate([data.clean_labels(d7.iloc[i7]),Yt[~v]]).astype(np.float32)); del A,B; gc.collect(); print(XX.shape,flush=True)
VC,VN=torch.from_numpy(F(d.med[d.val],d.rad[d.val])),torch.from_numpy(F(med[v],rad[v])); apv=apn[v]
class Net(nn.Module):
    def __init__(s): super().__init__(); s.b=nn.Sequential(nn.Dropout(.2),nn.Linear(1280,256),nn.GELU(),nn.Dropout(.5)); s.o=nn.Linear(256,10)
    def forward(s,x): return s.o(s.b(x))
def pred(nt,x):
    nt.eval()
    with torch.no_grad(): return nt(x).numpy()
L=[]; best={}; t0=time.time()
for seed in range(3):
    torch.manual_seed(seed); nt=Net(); op=torch.optim.AdamW(nt.parameters(),lr=5e-4,weight_decay=.05); EP=6; N=len(XX); sch=torch.optim.lr_scheduler.OneCycleLR(op,1e-3,total_steps=EP*(N//512+1))
    for ep in range(EP):
        nt.train(); pr=torch.randperm(N)
        for k in range(0,N,512):
            j=pr[k:k+512]; o=nt(XX[j].float()); dd=dom[j]; o=torch.where(dd[:,None],o[:,5:],o[:,:5]); l=nn.functional.binary_cross_entropy_with_logits(o,YY[j]); op.zero_grad(); l.backward(); op.step(); sch.step()
        pc,pv=pred(nt,VC),pred(nt,VN); r=dict(seed=seed,epoch=ep+1,chex_val=macro_auc(Yc,pc[:,:5]),nih_val=macro_auc(Yn,pv[:,5:]),nih_val_AP=macro_auc(Yn[apv],pv[apv][:,5:]),chex_mean=macro_auc(Yc,pc[:,:5]+pc[:,5:]),nih_mean=macro_auc(Yn,pv[:,:5]+pv[:,5:])); L.append(r); print({k_:round(v_,4) for k_,v_ in r.items()},round(time.time()-t0),flush=True)
        best[seed,ep+1]={k_:t_.clone() for k_,t_ in nt.state_dict().items()}
L=pd.DataFrame(L); L.to_csv(OUT+'u9_small_network_validation.csv',index=False); torch.save(dict(best=best,cm=cm,sm=sm,cr=cr,sr=sr),'/home/claude/exp/u8/u9_nets.pt')
s2c,s2n=M2.score(d.med[d.val],d.rad[d.val]),M2.score(med[v],rad[v]); print('two-hospital model on validation: CheXpert',round(macro_auc(Yc,s2c),4),'NIH',round(macro_auc(Yn,s2n),4),'NIH AP',round(macro_auc(Yn[apv],s2n[apv]),4))


# %%

XX=None; gc.collect()
def netp(ep,x):
    o=[]; nt=Net()
    for s_ in range(3): nt.load_state_dict(best[s_,ep]); o.append(pred(nt,x))
    return np.mean(o,0)
REF=torch.from_numpy(F(d.med[d.train],d.rad[d.train])); G=[]
for ep in range(1,7):
    rf=netp(ep,REF); mu,sd=rf.mean(0),rf.std(0); zc,zn=(netp(ep,VC)-mu)/sd,(netp(ep,VN)-mu)/sd
    for hw in (0,.25,.4,.5,.6):          # share of the NIH outputs inside the network
        nc,nn_=(1-hw)*zc[:,:5]+hw*zc[:,5:],(1-hw)*zn[:,:5]+hw*zn[:,5:]
        for w in np.round(np.arange(0,1.01,.1),1): a,b=(1-w)*s2c+w*nc,(1-w)*s2n+w*nn_; G.append(dict(epoch=ep,nih_share=hw,w=w,chex=macro_auc(Yc,a),nih=macro_auc(Yn,b),nih_AP=macro_auc(Yn[apv],b[apv])))
G=pd.DataFrame(G); G['mean']=(G.chex+G.nih)/2; G.to_csv(OUT+'u9_small_network_weight.csv',index=False); print(G.sort_values('mean',ascending=False).head(12).round(4).to_string(index=False)); print(G[(G.w==0)].iloc[:1].round(4).to_string(index=False))


# %%

sys.path.insert(0,'/home/claude/cxr_agent'); from evaluate import auc_table
rf=netp(6,REF); MU,SD=rf.mean(0),rf.std(0)
def netscore(a,b): z=(netp(6,torch.from_numpy(F(a,b)))-MU)/SD; return .6*z[:,:5]+.4*z[:,5:]
s2t=M2.score(d.nih_med,d.nih_rad); mix=.3*s2t+.7*netscore(d.nih_med,d.nih_rad); s2x=M2.score(d.med[d.test],d.rad[d.test]); mixx=.3*s2x+.7*netscore(d.med[d.test],d.rad[d.test])
vp=d.nih['View Position'].to_numpy(); T=[]
for nm,Y,PP,A,B,nb in (('NIH, AP view',d.nih_Y[vp=='AP'],d.nih_patient[vp=='AP'],s2t[vp=='AP'],mix[vp=='AP'],300),('NIH, all',d.nih_Y,d.nih_patient,s2t,mix,300),('CheXpert test',d.Y[d.test],d.patient[d.test],s2x,mixx,1000)):
    T.append(auc_table(nm,Y,PP,{'two-hospital model':A,'with small network':B},[('with small network','two-hospital model')],nb)); print(T[-1].round(4).to_string(index=False),flush=True)
pd.concat(T).to_csv(OUT+'u9_small_network_test.csv',index=False)
nf=(d.nih['Finding Labels']=='No Finding').to_numpy(); q=[]
for v_ in ('AP','PA'):
    k=vp==v_
    for j,f in enumerate(FIVE):
        y=d.nih_Y[:,j]==1; q.append(dict(view=v_,finding=f,positives=int((y&k).sum()),all_neg=auc(y[k],s2t[k,j]),healthy_neg=auc(y[k&(y|nf)],s2t[k&(y|nf),j]),sick_neg=auc(y[k&(y|~nf)],s2t[k&(y|~nf),j]),healthy_share=nf[k].mean()))
q=pd.DataFrame(q); q.to_csv(OUT+'u9_ap_pa_why.csv',index=False); print(q.round(3).to_string(index=False)); print(q.groupby('view')[['all_neg','healthy_neg','sick_neg','healthy_share']].mean().round(3)); print('images per patient',d.nih.groupby('View Position')['Patient ID'].agg(lambda x:len(x)/x.nunique()))


# %%

sys.path.insert(0,'/home/claude/exp'); import u5_lib as u5, os; from scipy.ndimage import gaussian_filter
U='/home/claude/exp/u5/'; names=np.load(U+'u5_rad_boxes.npz')['box_names']; bx,MK=u5.load_boxes(U,names); bx['patient']=bx.image.map(dict(zip(d.nih['Image Index'],d.nih['Patient ID'].astype(str))))
mz=np.load(os.environ['CS_WORKDIR']+'/.cache/u8_maps.npz'); print(mz.files); O=mz['content_place']; pa=bx.patient.to_numpy()
def folds(p,k,seed): u=np.random.default_rng(seed).permutation(np.unique(p)); f={v:j%k for j,v in enumerate(u)}; return np.array([f[v] for v in p])
fo=folds(pa,5,20261224); PR=1/(1+np.exp(-O)); sg=(0,.5,.75,1,1.5,2); H={s:u5.hits(u5.up128(O if s==0 else np.stack([gaussian_filter(x,s,mode='constant') for x in PR])),MK) for s in sg}
SM=np.zeros(len(bx)); PK=PR.reshape(len(PR),-1).max(1); SHOW=np.zeros(len(bx),bool); ch=[]
for f in u5.F3:
    for k in range(5):
        te=((bx.finding==f)&(fo==k)).to_numpy(); tr=((bx.finding==f)&(fo!=k)).to_numpy(); s=max(sg,key=lambda s:H[s][tr].mean()); SM[te]=H[s][te]; c=np.median(PK[tr]); SHOW[te]=PK[te]>=c; ch.append((f,k,s,round(c,2)))
print(ch)
for f in u5.F3:
    q=(bx.finding==f).to_numpy(); print(f,q.sum(),'plain',H[0][q].mean().round(3),'smoothed',SM[q].mean().round(3),'| sure:',SHOW[q].sum(),'plain',H[0][q&SHOW].mean().round(3),'smoothed',SM[q&SHOW].mean().round(3),'| unsure plain',H[0][q&~SHOW].mean().round(3))
u_,iv=np.unique(pa,return_inverse=True); W8=np.random.default_rng(20261223).multinomial(len(u_),np.ones(len(u_))/len(u_),size=5000)[:,iv]; S2=[(bx.finding==f).to_numpy() for f in ('Atelectasis','Pleural Effusion')]; x=SM-H[0]
b=np.mean([(W8[:,s]@x[s])/W8[:,s].sum(1) for s in S2],0); print('PRIMARY smoothed minus plain',np.mean([x[s].mean() for s in S2]).round(3),np.percentile(b,[2.5,97.5]).round(3))
rows9=[]
for f in u5.F3:
    q=(bx.finding==f).to_numpy()
    for nm,v_,k in (('plain, all',H[0],q),('smoothed, all',SM,q),('plain, sure half',H[0],q&SHOW),('plain, unsure half',H[0],q&~SHOW)):
        e=(W8[:,k]@v_[k])/np.maximum(W8[:,k].sum(1),1); rows9.append(dict(finding=f,map=nm,images=int(k.sum()),hit=v_[k].mean(),lo=np.percentile(e,2.5),hi=np.percentile(e,97.5)))
R9=pd.DataFrame(rows9); R9.to_csv(OUT+'u9_heatmaps.csv',index=False); print(R9.round(3).to_string(index=False))


# %%

R9=R9.rename(columns={'map':'kind'}) if 'map' in R9 else R9
# Shows: fig_outside_test.png: Outside test: three panels. Macro AUC at Indiana is 0.935 for the two-hospital model and 0.921 for the old adapter. With 300 labels the new rule answers 38.5% at Indiana, the earlier rule 19.4%. Sure maps hit 69% and 80%.
# Methods: fig_outside_test.png
# 1. Left: 3,818 frontal X-rays of 3,689 Indiana (Open-I) patients, labels from the hand-made MeSH codes, mean AUC of five findings; bars are 95% intervals from resampling patients.
# 2. Middle: share of questions the agent answers when its limits are set with a given number of local labelled images; mean of 20 random draws, shading from the lowest to the highest draw; tested on other images.
# 3. The new rule starts from the calibration of another hospital, the earlier rule (U8) uses local labels alone.
# 4. Right: share of heat-map peaks inside the radiologist's box in NIH images, 5 folds by patient, for the more sure and the less sure half of the maps; bars are 95% intervals.
fig,(a1,b1_,c1)=plt.subplots(1,3,figsize=(7.05,3.0),layout='constrained')
for i,(k,l) in enumerate(nm[::-1]):
    r_=t.loc[k]; a1.errorbar(r_.value,i,xerr=[[r_.value-r_.lo],[r_.hi-r_.value]],fmt='o',c=BLU if i==0 else GRY,ms=5.5,capsize=2,lw=1.2); a1.annotate(f'{r_.value:.3f}',(r_.value,i),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
a1.set_yticks(range(4),[l for _,l in nm[::-1]]); a1.set_ylim(-.5,3.6); a1.set_xlim(.72,.97); a1.set_xticks([.75,.85,.95]); a1.set_xlabel('Macro AUC, Indiana'); a1.set_title('A hospital never seen'); a1.grid(axis='x',c='#E6E6E6',lw=.6); a1.set_axisbelow(True)
for ru,co,ls,mk in (('new rule',BLU,'-','o'),('U8 rule',GRY,'--','s')):
    q_=fi[(fi.rule==ru)&(fi.n>0)].groupby('n').answered.agg(['mean','min','max'])*100; b1_.plot(q_.index,q_['mean'],ls,c=co,marker=mk,ms=5,label={'new rule':'new rule','U8 rule':'earlier rule'}[ru]); b1_.fill_between(q_.index,q_['min'],q_['max'],color=co,alpha=.15,lw=0)
b1_.set_xscale('log'); b1_.set_xticks([100,300,1000],['100','300','1k']); b1_.minorticks_off(); b1_.set_xlim(85,1200); b1_.set_ylim(-2,68); b1_.set_yticks([0,20,40,60]); b1_.set_xlabel('Local labelled images'); b1_.set_ylabel('Questions answered, %'); b1_.set_title('Fewer labels needed'); b1_.grid(axis='y',c='#E6E6E6',lw=.6); b1_.legend(loc='upper left')
for i,f in enumerate(('Atelectasis','Pleural Effusion')):
    for off,m_,co,mk,lb in ((-.13,'plain, sure half',BLU,'o','sure map'),(.13,'plain, unsure half',GRY,'s','unsure map')):
        r_=R9[(R9.finding==f)&(R9.kind==m_)].iloc[0]; c1.errorbar(i+off,100*r_.hit,yerr=[[100*(r_.hit-r_.lo)],[100*(r_.hi-r_.hit)]],fmt=mk,c=co,ms=5.5,capsize=2,lw=1.2,label=lb if i==0 else None)
c1.set_xticks([0,1],['Atelectasis','Pleural\nEffusion']); c1.set_xlim(-.5,1.5); c1.set_ylim(0,130); c1.set_yticks([0,25,50,75,100]); c1.set_ylabel('Peak inside the box, %'); c1.set_title('Maps know if unsure'); c1.grid(axis='y',c='#E6E6E6',lw=.6); c1.set_axisbelow(True); c1.legend(loc='upper left')
fig.savefig('fig_outside_test.png'); check_figure(fig,'fig_outside_test.png',final_width_in=7.2,min_pt=7); plt.close(fig)
import os; [os.remove(p) for p in __import__('glob').glob('figures/12-1-xy71r3.png')]
