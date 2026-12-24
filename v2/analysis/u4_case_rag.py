"""U4 case-based RAG: development on train/validation, then the pre-declared tests. Cells in the order they ran.
Needs le.py, up.py and the private data files. The drawing cell uses the figure helpers of the Claude Science plugin."""
import sys,re; sys.path.insert(0,'/home/claude/exp')
from le import *
torch.set_num_threads(2)
rp=pd.read_csv(H+'reports.csv').fillna(''); z=np.load('/home/claude/exp/feat/report_image_features.npz')
pat=split_df.patient.astype(str).to_numpy(); study=split_df.Path.str.extract(r'(patient\d+/study\d+)')[0].to_numpy()
rp=rp.set_index('study').loc[z['study']].reset_index(); F=unit_rows(z['feat'])
bad=set(pat[VAL])|set(pat[TEST]); ok=~rp.patient.isin(bad).to_numpy(); DB=np.flatnonzero(ok)
print('reports with a feature',len(rp),'usable (no val/test patient)',len(DB),'patients',rp.patient[DB].nunique(),'| overlap check',len(set(rp.patient[DB])&bad))
RU={'Atelectasis':r'atelecta','Cardiomegaly':r'cardiomegaly|enlarged (?:cardiac|heart)|(?:cardiac silhouette|heart)(?: size)? (?:is |remains |appears )?(?:\w+ )?enlarged|cardiac enlargement|enlargement of the (?:cardiac|heart)',
'Consolidation':r'consolidat','Edema':r'edema|vascular congestion|pulmonary congestion|fluid overload|heart failure','Pleural Effusion':r'effusion|pleural fluid',
'Enlarged Cardiomediastinum':r'widen\w+[^.]{0,25}mediastin|mediastin\w+[^.]{0,20}(?:widen|enlarg|prominen)|enlarged cardiomediastin|cardiomediastinal silhouette (?:is |remains )?(?:\w+ )?enlarged','Lung Lesion':r'nodul|\bmass(?:es)?\b|lesion|tumor|cavit','Lung Opacity':r'opaci|infiltrat|airspace disease|air.space disease|reticular|interstitial (?:marking|prominence)',
'Pneumonia':r'pneumonia|infection|infectious|aspiration','Pneumothorax':r'pneumothora','Pleural Other':r'pleural thickening|fibrothorax|pleural (?:scar|plaque)','Fracture':r'fractur'}
PRE=re.compile(r'\b(?:no|without|negative for|free of|clear of|resolved|resolution of|not|rule out|exclude|absence of|nor)\b[^.;]{0,80}$'); POST=re.compile(r'^[^.;]{0,30}\b(?:has resolved|have resolved|is not seen|not identified|not visualized|is excluded)\b')
def sents(t): return [s.strip() for s in re.split(r'(?<=[a-z\)])\.\s+|\n|(?<=[a-z])\s+\d\.\s*|;\s*',re.sub(r'\s+',' ',t.lower())) if len(s.strip())>3]
def aff(ss,p): return any(not PRE.search(s[:m.start()]) and not POST.search(s[m.end():]) for s in ss for m in re.finditer(p,s))
DN=list(RU); RL=np.array([[aff(ss,p) for p in RU.values()] for ss in ((sents(a_+' . '+b_)) for a_,b_ in zip(rp.findings,rp.impression))],dtype=np.int8)
L12=split_df[DN].to_numpy(); ix={s:i for i,s in enumerate(rp.study)}
# automatic check of the word rules: our training images that have their own report, against their CheXpert labels
m=[(i,ix[study[i]]) for i in TRAIN if study[i] in ix]; A_=np.array([i for i,_ in m]); B_=np.array([j for _,j in m]); print('training images with own report',len(m))
chk=[]
for j,d in enumerate(DN):
    y=L12[A_,j]==1; r=RL[B_,j]==1; po=(y==r).mean(); pe=y.mean()*r.mean()+(1-y.mean())*(1-r.mean()); chk.append(dict(disease=d,label_rate=y.mean(),rule_rate=r.mean(),precision=(y&r).sum()/max(r.sum(),1),recall=(y&r).sum()/max(y.sum(),1),kappa=(po-pe)/(1-pe),db_positive=int(RL[DB,j].sum())))
CK=pd.DataFrame(chk); print(CK.round(3).to_string(index=False)); CK.to_csv('u4_rule_check.csv',index=False)
# neighbours: validation queries, database without val/test patients
Fd=F[DB]; Rd=RL[DB].astype(np.float32); Xv=XN.numpy()
S=Xv[VAL]@Fd.T; od=np.argsort(-S,1)[:,:1000]; prior=Rd.mean(0)
def evid(S,od,k,T): 
    s=np.take_along_axis(S,od[:,:k],1); w=np.exp((s-s[:,:1])/T); return (np.einsum('nk,nkd->nd',w,Rd[od[:,:k]])+2*prior)/(w.sum(1,keepdims=True)+2)
def m5(ids,P): return np.mean([auc(Y[ids,j],P[:,j]) for j in range(5)])
print('order of first five',DN[:5],CLASS_NAMES)
for k in (5,10,20,50,100,200,500): print(k,[round(m5(VAL,evid(S,od,k,T)),4) for T in (.02,.05,.1,10)])
del S

# %%
HED=re.compile(r'\b(?:possib\w+|may|might|could|versus|vs|question\w*|suspicious|cannot be excluded|not excluded|cannot exclude|potential\w*|suggest\w*|concern\w*|differential|either|probabl\w+|likely)\b')
def aff2(ss,p): return aff([s for s in ss if not HED.search(s)],p)
SS=[sents(a_+' . '+b_) for a_,b_ in zip(rp.findings,rp.impression)]
RL2=np.array([[aff2(ss,p) for p in RU.values()] for ss in SS],dtype=np.int8)
def kap(y,r): po=(y==r).mean(); pe=y.mean()*r.mean()+(1-y.mean())*(1-r.mean()); return (po-pe)/(1-pe)
K=np.array([[kap(L12[A_,j]==1,R[B_,j]==1) for j in range(12)] for R in (RL,RL2)]); print('kappa plain ',K[0].round(2),K[0].mean().round(3)); print('kappa no-hedge',K[1].round(2),K[1].mean().round(3))
# per-disease choice on training labels only
use=K.argmax(0); RB=np.where(use[None]==0,RL,RL2); print('hedge filter used for',[DN[j] for j in range(12) if use[j]])
def fitw(Xt,Yt,l2,ep=300):  # logistic regression, full batch LBFGS
    Xt=torch.tensor(np.asarray(Xt,np.float32)); Yt=torch.tensor(np.asarray(Yt,np.float32)); W=torch.zeros(Xt.shape[1],Yt.shape[1],requires_grad=True); b=torch.zeros(Yt.shape[1],requires_grad=True)
    o=torch.optim.LBFGS([W,b],max_iter=ep,line_search_fn='strong_wolfe',tolerance_change=1e-9)
    def c(): o.zero_grad(); L=nn.functional.binary_cross_entropy_with_logits(Xt@W+b,Yt,reduction='sum')/len(Xt)+l2/len(Xt)*W.square().sum(); L.backward(); return L
    o.step(c); return W.detach().numpy(),b.detach().numpy()
Xa=XN.numpy(); res=[]
for l2 in (.01,.1,1):
    W,b=fitw(Xa[TRAIN],Y[TRAIN],l2); print('A label probe 3,320',l2,round(m5(VAL,Xa[VAL]@W+b),4))
for nm,R in (('plain',RL),('best',RB)):
    for l2 in (.01,.1,1,10):
        W,b=fitw(Fd,R[DB,:5],l2); print('B report probe 18,478',nm,l2,round(m5(VAL,Xa[VAL]@W+b),4))
Rd=RB[DB].astype(np.float32); prior=Rd.mean(0); S=Xa[VAL]@Fd.T; od=np.argsort(-S,1)[:,:1000]
print('raw space, best rules',{k:round(m5(VAL,evid(S,od,k,10)),4) for k in (20,50,100,200)})
# image pairs with own labels only (is the 18,478 the reason, or retrieval itself?)
S3=Xa[VAL]@Xa[TRAIN].T; o3=np.argsort(-S3,1); print('neighbours among 3,320 labelled',{k:round(m5(VAL,Y[TRAIN][o3[:,:k]].mean(1)),4) for k in (20,50,100,200)})

# %%
import os,itertools
C_=os.environ['CS_WORKDIR']+'/.cache/'; os.makedirs(C_,exist_ok=True)
WA,bA=fitw(Xa[TRAIN],Y[TRAIN],.01); WB,bB=fitw(Fd,RB[DB],.01)     # A: 5 labels; B: 12 report-mined labels
W12,b12=fitw(Xa[TRAIN],L12[TRAIN],.1)
np.savez(C_+'u4_models.npz',WA=WA,bA=bA,WB=WB,bB=bB,W12=W12,b12=b12,RB=RB,DB=DB,use=use)
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
a_v=Xa[VAL]@WA+bA; b_v=Xa[VAL]@WB+bB
P_db=Fd@WB+bB; sB=P_db.std(0); 
def space(q): return unit_rows(q/sB)
Sg=space(b_v)@space(P_db).T; og=np.argsort(-Sg,1)[:,:1000]
print('A',round(m5(VAL,a_v),4),'B',round(m5(VAL,b_v),4))
print('retrieval in report-finding space',{k:round(m5(VAL,evid(Sg,og,k,10)),4) for k in (20,50,100,200,500)})
def zs(x,ref): return (x-ref.mean(0))/ref.std(0)
a_t=Xa[TRAIN]@WA+bA; b_t=Xa[TRAIN]@WB+bB
for w in np.arange(0,1.01,.1): print('A+B w_B',round(w,1),round(m5(VAL,(1-w)*zs(a_v,a_t)+w*zs(b_v[:,:5],b_t[:,:5])),4),end=' | ')
print()
for nm,E in (('raw k100',evid(S,od,100,10)),('raw k200',evid(S,od,200,10)),('finding k100',evid(Sg,og,100,10))):
    le_=lg(E[:,:5]); ze=(le_-le_.mean(0))/le_.std(0)
    print(nm,'+ A',[round(m5(VAL,(1-w)*zs(a_v,a_t)+w*ze),4) for w in (0,.2,.4,.6)],'+ (A+B)/2',[round(m5(VAL,(1-w)*(zs(a_v,a_t)+zs(b_v[:,:5],b_t[:,:5]))/2+w*ze),4) for w in (0,.1,.2,.3,.4,.6)])
# 12-disease ranking on validation
def rk(P,L):
    q=L.sum(1)>0; P,L=P[q],L[q]; o=np.argsort(-P,1,kind='stable'); h=np.take_along_axis(L,o,1); c=h.cumsum(1); r=np.arange(1,13); return dict(MRR=(1/(h.argmax(1)+1)).mean(),MAP=((c/r)*h).sum(1).__truediv__(h.sum(1)).mean(),n=len(h))
sg=lambda x:1/(1+np.exp(-x)); prev=np.tile(L12[TRAIN].mean(0),(len(VAL),1))
for nm,P in (('fixed',prev),('learned 12',sg(Xa[VAL]@W12+b12)),('report probe',sg(b_v)),('retrieved reports raw k100',evid(S,od,100,10)),('retrieved k20',evid(S,od,20,10)),('retrieved finding-space k100',evid(Sg,og,100,10)),('mean learned+report',(sg(Xa[VAL]@W12+b12)+sg(b_v))/2)): print(nm,rk(P,L12[VAL]))
# agent v2: does agreement between classifier and retrieved reports tell us when we are wrong?
def thr(y,s): u=np.quantile(s,np.linspace(.02,.98,97)); return u[np.argmax([((s>=t)&(y==1)).sum()/(y==1).sum()+((s<t)&(y==0)).sum()/(y==0).sum() for t in u])]
E=evid(S,od,100,10); yv=Y[VAL]; ta=np.array([thr(yv[:,j],a_v[:,j]) for j in range(5)]); te=np.array([thr(yv[:,j],E[:,j]) for j in range(5)])
da,de=a_v>=ta,E[:,:5]>=te; ag=da==de; er=da!=(yv==1); mg=np.abs(zs(a_v,a_t)-(ta-a_t.mean(0))/a_t.std(0)); cov=ag.mean(); q=mg>=np.quantile(mg,1-cov)
print('agree share',cov.round(3),'error agree',er[ag].mean().round(3),'error disagree',er[~ag].mean().round(3),'| margin rule same share: kept',er[q].mean().round(3),'deferred',er[~q].mean().round(3),'| all',er.mean().round(3))

# %%
import json
import up
YT_=Y[TEST]; GP=pat[TEST]; X_=Xa
at=X_[TEST]@WA+bA; bt_=X_[TEST]@WB+bB; ab=(zs(at,a_t)+zs(bt_[:,:5],b_t[:,:5]))/2
# old system, exactly as reported
tr={t['image_index']:t['verification'] for t in json.load(open('/home/claude/chest-xray-graph-rag/results/agent_traces_test.json'))}
old=disease_retrieval(KG).astype(float); 
for j,c in enumerate(CLASS_NAMES):
    for i in TEST: old[i,ALL_DISEASES.index(c)]+=.1*bool(tr[int(i)]['supporting_findings'][c])
old=old[TEST][:,[ALL_DISEASES.index(d) for d in DN]]
St=space(bt_)@space(P_db).T; ot=np.argsort(-St,1)[:,:100]; Ec=evid(St,ot,100,10)
prevT=np.tile(L12[TRAIN].mean(0),(len(TEST),1)); LTe=L12[TEST]; q=LTe.sum(1)>0
def perq(P):
    P_,L=P[q],LTe[q]; o=np.argsort(-P_,1,kind='stable'); h=np.take_along_axis(L,o,1); c=h.cumsum(1); r=np.arange(1,13); return dict(MRR=1/(h.argmax(1)+1),MAP=((c/r)*h).sum(1)/h.sum(1),Hit1=h[:,0]*1.,Hit3=h[:,:3].max(1)*1.)
rng=np.random.default_rng(20261224); RN=[perq((Rd[rng.integers(0,len(Rd),(len(TEST),100))].mean(1)*100+2*prior)/102) for _ in range(200)]
rnd={k:np.mean([r[k] for r in RN],0) for k in RN[0]}
SY={'Old graph + agent':perq(old),'Random 100 reports':rnd,'Fixed prevalence list':perq(prevT),'Case retrieval (100 reports)':perq(Ec),'Report probe (B)':perq(bt_),'Learned ranker (labels)':perq(sg(X_[TEST]@W12+b12))}
T4=pd.DataFrame([dict(system=k,n=len(v['MAP']),**{m:v[m].mean() for m in v}) for k,v in SY.items()]); print(T4.round(3).to_string(index=False))
u,inv=np.unique(GP[q],return_inverse=True); wt=np.random.default_rng(20261223).multinomial(len(u),np.ones(len(u))/len(u),size=20000)[:,inv]; D4=[]
for ref in ('Old graph + agent','Fixed prevalence list','Random 100 reports','Report probe (B)'):
    for m in ('MAP','MRR'):
        d=SY['Case retrieval (100 reports)'][m]-SY[ref][m]; b=(wt@d)/wt.sum(1); D4.append(dict(reference=ref,metric=m,diff=d.mean(),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
D4=pd.DataFrame(D4); print(D4.round(3).to_string(index=False)); T4.to_csv('u4_retrieval.csv',index=False); D4.to_csv('u4_retrieval_diffs.csv',index=False)
# macro AUC on CheXpert test and NIH
Fn=unit_rows(up.M['med_nih']); NP=up.nih['Patient ID'].astype(str).to_numpy(); fl=up.nih['Finding Labels']; NL=['Atelectasis','Cardiomegaly','Consolidation','Edema','Effusion']; YN=np.stack([fl.str.split('|').map(lambda l:n in l) for n in NL],1).astype(int)
an=Fn@WA+bA; bn=Fn@WB+bB; abn=(zs(an,a_t)+zs(bn[:,:5],b_t[:,:5]))/2
Sn=space(bn)@space(P_db).T; on=np.argpartition(-Sn,100,1)[:,:100]; En=(Rd[on].sum(1)+2*prior)/102
o5=[]
for ds,y,g,Q in (('CheXpert test',YT_,GP,{'A':at,'B':bt_[:,:5],'A+B':ab,'cases':Ec[:,:5]}),('NIH',YN,NP,{'A':an,'B':bn[:,:5],'A+B':abn,'cases':En[:,:5]})):
    for k,s in Q.items():
        n=5000 if ds!='NIH' else 1000; ci=up.boot(g,lambda i:up.mac(y[i],s[i]),n); r=dict(data=ds,model=k,macro=up.mac(y,s),lo=ci[0],hi=ci[1],**{c:auc(y[:,j],s[:,j]) for j,c in enumerate(CLASS_NAMES)})
        if k!='A': f=lambda i:(lambda a1,a2:None if a1 is None else a1-a2)(up.mac(y[i],s[i]),up.mac(y[i],Q['A'][i])); c2=up.boot(g,f,n); r.update(minus_A=f(slice(None)),d_lo=c2[0],d_hi=c2[1])
        o5.append(r)
M5=pd.DataFrame(o5); print(M5.round(3).to_string(index=False)); M5.to_csv('u4_auc.csv',index=False)
np.savez(C_+'u4_test.npz',at=at,bt=bt_,ab=ab,Ec=Ec,ot=ot,old=old)

# %%
rows=[]; pdb=rp.patient.to_numpy()[DB]; ptr=pat[TRAIN]
def pick(p,n,g):  # whole patients until n images
    u=g.permutation(np.unique(p)); r={k:i for i,k in enumerate(u)}; o=np.argsort([r[k] for k in p],kind='stable'); return o[:n]
for n in (100,300,1000,3320,10000,18478):
    for s in range(5 if n<18478 else 1):
        i=pick(pdb,n,np.random.default_rng(s)); W,b=fitw(Fd[i],RB[DB][i][:,:5],.01 if n>=3000 else .1); rows.append(('reports, no labels',n,s,m5(VAL,Xa[VAL]@W+b)))
for n in (100,300,1000,3320):
    for s in range(5 if n<3320 else 1):
        i=pick(ptr,n,np.random.default_rng(s)); W,b=fitw(Xa[TRAIN][i],Y[TRAIN][i],.01 if n>=3000 else .1); rows.append(('CheXpert labels',n,s,m5(VAL,Xa[VAL]@W+b)))
RC=pd.DataFrame(rows,columns=['source','n','seed','val_auc']); RC.to_csv('u4_reports_vs_labels.csv',index=False); print(RC.groupby(['source','n']).val_auc.agg(['mean','min','max','count']).round(4))

# %%
exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7)); BLU,ORA,GRY='#1F5FA8','#C8580A','#6B6B6B'
qk=['Case retrieval (100 reports)','Fixed prevalence list','Random 100 reports','Old graph + agent']; nmz=['Case retrieval\n(100 real reports)','Fixed list','100 random reports','Old graph + agent']
# Shows: fig_u4_case_rag.png: Case-based RAG: left, ranking MAP of four systems, 0.725 for case retrieval and 0.412 for the old system; middle, AUC change from adding report models; right, validation AUC by training images, reports or labels.
# Methods: fig_u4_case_rag.png
# 1. For each test image, found the 100 most similar X-rays of other patients and counted which diseases their radiology reports affirm.
# 2. Left: mean average precision when ranking 12 diseases for 146 test images; bars are 95% intervals from resampling patients.
# 3. Middle: macro AUC of five findings, minus a linear model trained on 3,320 CheXpert labels; the report model learned only from report text; bars are 95% patient intervals.
# 4. Right: validation AUC of linear models trained on more and more images, with targets from reports or from CheXpert labels; points are means of five random draws, one run at the full size.
fig,(a,b,c)=plt.subplots(1,3,figsize=(7.1,2.9),layout='constrained',gridspec_kw=dict(width_ratios=[1,1,1.05]))
for i,k in enumerate(qk[::-1]):
    v=SY[k]['MAP']; bs=(wt@v)/wt.sum(1); l,h=np.percentile(bs,[2.5,97.5]); m=v.mean(); a.errorbar(m,i,xerr=[[m-l],[h-m]],fmt='o' if k==qk[0] else 's',c=BLU if k==qk[0] else GRY,ms=5,capsize=2.5,lw=1.3)
a.set_yticks(range(4),nmz[::-1]); a.set_xlim(.3,.82); a.set_ylim(-.5,3.5); a.set_xticks([.3,.4,.5,.6,.7,.8]); a.set_xlabel('Ranking MAP, test'); a.set_title('Real reports beat old graph')
yy=0; lab=[]
for ds in ('NIH','CheXpert test'):
    for mo,t in (('A+B','labels + reports'),('B','reports only')):
        r=M5[(M5.data==ds)&(M5.model==mo)].iloc[0]; sig=r.d_lo>0; b.errorbar(r.minus_A,yy,xerr=[[r.minus_A-r.d_lo],[r.d_hi-r.minus_A]],fmt='o',c=BLU if sig else GRY,mfc=None if sig else 'white',ms=5,capsize=2.5,lw=1.3); lab.append(f"{'NIH' if ds=='NIH' else 'CheXpert'}:\n{t}"); yy+=1
b.axvline(0,c=GRY,lw=.8,ls='--',zorder=0); b.set_yticks(range(4),lab); b.set_ylim(-.5,3.5); b.set_xlim(-.013,.021); b.set_xticks([-.01,0,.01,.02]); b.set_xlabel('AUC minus label model'); b.set_title('Reports match labels')
for s,co,m,ls in (('reports, no labels',BLU,'o','-'),('CheXpert labels',ORA,'s','--')):
    g=RC[RC.source==s].groupby('n').val_auc.agg(['mean','min','max']); c.fill_between(g.index,g['min'],g['max'],color=co,alpha=.15,lw=0); c.plot(g.index,g['mean'],c=co,marker=m,ls=ls,ms=4,lw=1.3,label='report text' if 'rep' in s else s)
c.set_xscale('log'); c.set_xticks([100,1000,10000],['100','1k','10k']); c.set_ylim(.7,.83); c.set_xlabel('Training images'); c.set_ylabel('Validation macro AUC'); c.set_title('Fewer labels needed'); c.legend(loc='lower right',title=None); c.grid(axis='y',c='#E6E6E6',lw=.6)
fig.savefig('fig_u4_case_rag.png'); check_figure(fig,'fig_u4_case_rag.png',final_width_in=7.2,min_pt=7); plt.close(fig)