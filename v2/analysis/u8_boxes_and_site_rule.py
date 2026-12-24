"""U8 parts C and D: cells in the order they ran, in one session."""
import sys; sys.path.insert(0,'/home/claude/exp'); sys.path.insert(0,'/home/claude/cxr_agent'); sys.dont_write_bytecode=True
import numpy as np,pandas as pd,torch,u5_lib as u5; torch.set_num_threads(2)
U='/home/claude/exp/u5/'; z=np.load(U+'u5_rad_boxes.npz'); names=z['box_names']; G=z['grid'].astype(np.float32).transpose(0,2,3,1)
meta=pd.read_csv(U+'nih_test_meta.csv'); pid=dict(zip(meta['Image Index'],meta['Patient ID'].astype(str)))
bx,MK=u5.load_boxes(U,names); bx['patient']=bx.image.map(pid); print(len(bx),bx.patient.nunique(),G.shape)
mu=G.reshape(-1,768).mean(0); sc=np.sqrt(((G.reshape(-1,768)-mu)**2).sum(1).mean()); X=(G-mu)/sc*np.sqrt(768)/28      # one global scale, no labels used
c=(np.arange(12)+.5)/12*2-1; yy,xx=np.meshgrid(c,c,indexing='ij'); POS=np.stack([xx,yy,xx**2,yy**2,xx*yy],-1).astype(np.float32)
cell=lambda M:torch.nn.functional.adaptive_avg_pool2d(torch.tensor(M,dtype=torch.float32)[:,None],12)[:,0].numpy()
T=cell(MK)                                     # share of each cell inside the box = soft target
def fit(F,t,l2):
    F,t=torch.tensor(F),torch.tensor(t); w=torch.zeros(F.shape[1],requires_grad=True); b=torch.zeros(1,requires_grad=True); o=torch.optim.LBFGS([w,b],max_iter=150,line_search_fn='strong_wolfe')
    def cl(): o.zero_grad(); L=torch.nn.functional.binary_cross_entropy_with_logits(F@w+b,t)+l2*w[:min(768,len(w))].square().sum()/len(F); L.backward(); return L
    o.step(cl); return w.detach().numpy(),float(b)
def feats(i,kind):
    P=np.broadcast_to(POS,(len(i),12,12,5)); im=bx.i.to_numpy()[i]
    return np.concatenate([X[im],P],-1) if kind=='content+place' else X[im] if kind=='content' else P.copy()
def hit(maps,i): return u5.hits(u5.up128(maps),MK[i])
def folds(p,k,seed): u=np.random.default_rng(seed).permutation(np.unique(p)); f={v:j%k for j,v in enumerate(u)}; return np.array([f[v] for v in p])
fo=folds(bx.patient.to_numpy(),5,20261224); OUT={k:np.zeros((len(bx),12,12),np.float32) for k in('content+place','content','place')}; base=np.zeros((len(bx),128,128)); picked=[]
for f in u5.F3:
    I=np.flatnonzero((bx.finding==f).to_numpy())
    for k in range(5):
        tr,te=I[fo[I]!=k],I[fo[I]==k]; base[te]=MK[tr].mean(0); inn=folds(bx.patient.to_numpy()[tr],4,k)
        for kind in OUT:
            best=None
            for l2 in ((1,10,100,1000,10000) if kind!='place' else (0,)):
                if kind=='place': best=(0,0); break
                h=[]
                for j in range(4):
                    a,b=tr[inn!=j],tr[inn==j]; w,b0=fit(feats(a,kind).reshape(-1,feats(a[:1],kind).shape[-1]),T[a].ravel(),l2); h.append(hit(feats(b,kind)@w+b0,b))
                h=np.concatenate(h).mean(); best=max(best or (-1,0),(h,l2))
            w,b0=fit(feats(tr,kind).reshape(-1,feats(tr[:1],kind).shape[-1]),T[tr].ravel(),best[1]); OUT[kind][te]=feats(te,kind)@w+b0; picked.append((f,k,kind,best[1]))
    print(f,'done',flush=True)
HT={k:hit(v,np.arange(len(bx))) for k,v in OUT.items()}; HT['usual box place']=u5.hits(base,MK)
uu,iv=np.unique(bx.patient,return_inverse=True); W8=np.random.default_rng(20261223).multinomial(len(uu),np.ones(len(uu))/len(uu),size=5000)[:,iv]; S=[(bx.finding==f).to_numpy() for f in u5.F3]
m3=lambda v:np.mean([v[s].mean() for s in S]); b3=lambda v:np.mean([(W8[:,s]@v[s])/W8[:,s].sum(1) for s in S],0)
R=pd.DataFrame([dict(map=k,mean=m3(v),lo=np.percentile(b3(v),2.5),hi=np.percentile(b3(v),97.5),**{f:v[s].mean() for f,s in zip(u5.F3,S)},**{'ci_'+f:'%.3f to %.3f'%tuple(np.percentile((W8[:,s]@v[s])/W8[:,s].sum(1),[2.5,97.5])) for f,s in zip(u5.F3,S)}) for k,v in HT.items()]); print(R.round(3).to_string(index=False))
D=[]
for a in ('content+place','content','place'):
    x=HT[a]-HT['usual box place']; b=b3(x); D.append(dict(map=a,finding='mean',diff=m3(x),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
    for f,s in zip(u5.F3,S): b=(W8[:,s]@x[s])/W8[:,s].sum(1); D.append(dict(map=a,finding=f,diff=x[s].mean(),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
D=pd.DataFrame(D); print(D.round(3).to_string(index=False)); import os; os.chdir('/home/claude/results'); R.to_csv('u8_boxmaps.csv',index=False); D.to_csv('u8_boxmaps_diffs.csv',index=False); np.savez(os.environ['CS_WORKDIR']+'/.cache/u8_maps.npz',**{k.replace('+','_'):v for k,v in OUT.items()})
prob=1/(1+np.exp(-u5.up128(OUT['content+place']))); en=(prob*MK).sum((1,2))/prob.sum((1,2))/MK.mean((1,2)); print('energy ratio',m3(en).round(2)); print(pd.DataFrame(picked,columns=['f','k','kind','l2']).query("kind!='place'").groupby(['f','kind']).l2.apply(list).to_string())

# %%
X=((G-mu)/sc).astype(np.float32)
def fit(F,t,l2):
    F,t=torch.from_numpy(np.ascontiguousarray(F,np.float32)),torch.from_numpy(np.array(t,np.float32)); w=torch.zeros(F.shape[1],requires_grad=True); b=torch.zeros(1,requires_grad=True); o=torch.optim.LBFGS([w,b],max_iter=150,line_search_fn='strong_wolfe')
    def cl(): o.zero_grad(); L=torch.nn.functional.binary_cross_entropy_with_logits(F@w+b,t)+l2*w[:(768 if len(w)>=768 else 0)].square().sum()/len(F); L.backward(); return L
    o.step(cl); return w.detach().numpy(),float(b)
def feats(i,kind):
    im=bx.i.to_numpy()[i]; P=np.broadcast_to(POS,(len(i),12,12,5)); return np.concatenate([X[im],P],-1) if kind=='content+place' else X[im] if kind=='content' else P.copy()
def hit(maps,i): return u5.hits(u5.up128(maps),MK[i])
def folds(p,k,seed): u=np.random.default_rng(seed).permutation(np.unique(p)); f={v:j%k for j,v in enumerate(u)}; return np.array([f[v] for v in p])
pa=bx.patient.to_numpy(); fo=folds(pa,5,20261224); OUT={k:np.zeros((len(bx),12,12),np.float32) for k in('content+place','content','place')}; base=np.zeros((len(bx),128,128)); picked=[]
flat=lambda i,k:feats(i,k).reshape(-1,{'content+place':773,'content':768,'place':5}[k])
for f in u5.F3:
    I=np.flatnonzero((bx.finding==f).to_numpy())
    for k in range(5):
        tr,te=I[fo[I]!=k],I[fo[I]==k]; base[te]=MK[tr].mean(0); inn=folds(pa[tr],4,k)
        for kind in OUT:
            best=(-1,0)
            if kind!='place':
                for l2 in (.1,1,10,100,1000):
                    h=[]
                    for j in range(4): a,b=tr[inn!=j],tr[inn==j]; w,b0=fit(flat(a,kind),T[a].ravel(),l2); h.append(hit(feats(b,kind)@w+b0,b))
                    best=max(best,(np.concatenate(h).mean(),l2))
            w,b0=fit(flat(tr,kind),T[tr].ravel(),best[1]); OUT[kind][te]=feats(te,kind)@w+b0; picked.append((f,k,kind,best[1]))
    print(f,'done',flush=True)
HT={k:hit(v,np.arange(len(bx))) for k,v in OUT.items()}; HT['usual box place']=u5.hits(base,MK)
uu,iv=np.unique(pa,return_inverse=True); W8=np.random.default_rng(20261223).multinomial(len(uu),np.ones(len(uu))/len(uu),size=5000)[:,iv]; S=[(bx.finding==f).to_numpy() for f in u5.F3]
m3=lambda v:np.mean([v[s].mean() for s in S]); b3=lambda v:np.mean([(W8[:,s]@v[s])/W8[:,s].sum(1) for s in S],0); q=lambda b:np.percentile(b,[2.5,97.5]); b1=lambda v,s:(W8[:,s]@v[s])/W8[:,s].sum(1)
R=[]; D=[]
for k,v in HT.items(): R+= [dict(map=k,finding='mean',hit=m3(v),lo=q(b3(v))[0],hi=q(b3(v))[1])]+[dict(map=k,finding=f,hit=v[s].mean(),lo=q(b1(v,s))[0],hi=q(b1(v,s))[1]) for f,s in zip(u5.F3,S)]
for a in ('content+place','content','place'):
    x=HT[a]-HT['usual box place']; D+=[dict(map=a,finding='mean',diff=m3(x),lo=q(b3(x))[0],hi=q(b3(x))[1])]+[dict(map=a,finding=f,diff=x[s].mean(),lo=q(b1(x,s))[0],hi=q(b1(x,s))[1]) for f,s in zip(u5.F3,S)]
R,D=pd.DataFrame(R),pd.DataFrame(D); print(R.round(3).to_string(index=False)); print(D.round(3).to_string(index=False)); import os; os.chdir('/home/claude/results'); R.to_csv('u8_boxmaps.csv',index=False); D.to_csv('u8_boxmaps_diffs.csv',index=False); os.makedirs(os.environ['CS_WORKDIR']+'/.cache',exist_ok=True); np.savez(os.environ['CS_WORKDIR']+'/.cache/u8_maps.npz',**{k.replace('+','_'):v for k,v in OUT.items()})
prob=1/(1+np.exp(-u5.up128(OUT['content+place']))); print('energy ratio',m3((prob*MK).sum((1,2))/prob.sum((1,2))/MK.mean((1,2))).round(2)); print(pd.DataFrame(picked,columns=['f','k','kind','l2']).groupby(['f','kind']).l2.apply(list).to_string())

# %%
for k_ in [k for k in sys.modules if k.startswith('cxragent')]: del sys.modules[k_]
from cxragent import data as cd; from cxragent.system import TwoEncoderModel; from cxragent.models import Head,sigmoid; from cxragent.calibrate import local_limits,local_probability; from cxragent.agent import decide,decision_quality
K='/home/claude/exp/u8/'; mdl,ex=TwoEncoderModel.load('/home/claude/cxr_agent/model.npz'); rows=pd.read_csv(K+'u8_rows.csv'); P=rows['Patient ID'].to_numpy(); u=np.unique(P)
hv=set(np.random.default_rng(1).choice(u,int(.1*len(u)),replace=False)); v=np.array([p in hv for p in P]); med=np.load(K+'u8_medclip.npy',mmap_mode='r')[v].astype(np.float32); rad=np.load(K+'u8_raddino.npy',mmap_mode='r')[v].astype(np.float32)
Yn=np.stack([rows['Finding Labels'][v].str.split('|').map(lambda x:n in x) for n in cd.NIH_NAMES],1).astype(int); Pv=P[v]; z=np.load(K+'nih_heads.npz'); wN=float(z['w'])
def hd(k): h=Head(z[k+'|W'],z[k+'|b'],z[k+'|centre'] if k+'|centre' in z.files else None,z[k+'|scale']); h.mean,h.std=z[k+'|mean'],z[k+'|std']; return h
HN={k:hd(k) for k in ('med','rad')}; two=lambda a,b:(1-wN)*mdl.score(a,b)+wN*(HN['med'].standard(a)+HN['rad'].standard(b))/2
sV=two(med,rad); print(len(sV),'NIH validation images',Yn.sum(0))
def ppv_emp(y,s,target,least=10):
    h=np.full(s.shape[1],np.inf)
    for j in range(s.shape[1]):
        o=np.argsort(-s[:,j]); c=np.cumsum(y[o,j]); n=np.arange(1,len(o)+1); ok=np.flatnonzero((c/n>=target)&(c>=least)); 
        if len(ok): h[j]=s[o[ok[-1]],j]
    return h
def ppv_fit(y,s,target): a,b=local_probability(y,s); return np.where(a>0,(np.log(target/(1-target))-b)/np.where(a>0,a,1),np.inf)
up_=np.unique(Pv); res=[]
for t in range(40):
    r=np.random.default_rng(t); c=np.isin(Pv,r.choice(up_,len(up_)//2,replace=False)); i=np.flatnonzero(c)[:3000]; e=~c
    lo,h95=local_limits(Yn[i],sV[i])
    for nm,hi in [('95% specificity',h95)]+[(f'{k} precision {q}',f(Yn[i],sV[i],q)) for q in (.5,.6,.7) for k,f in (('counted',ppv_emp),('fitted',ppv_fit))]:
        hi=np.maximum(hi,lo); D=decide(sV[e],lo,hi); q_=decision_quality(Yn[e],D); pr=(D==1); res.append(dict(rule=nm,**q_,present_right=(pr&(Yn[e]==1)).sum()/max(pr.sum(),1),present_share=pr.mean(),absent_wrong=((D==-1)&(Yn[e]==1)).sum()/(D==-1).sum()))
res=pd.DataFrame(res); print(res.groupby('rule',sort=False).mean().round(3).to_string()); print(res.groupby('rule',sort=False).present_right.std().round(3).to_dict())

# %%
for k_ in [k for k in sys.modules if k.startswith('cxragent')]: del sys.modules[k_]
from cxragent import data as cd; from cxragent.calibrate import limits_for_site; from cxragent.agent import decide,decision_quality; from cxragent.metrics import patient_bootstrap,ece; from cxragent.models import sigmoid
d=cd.load('/home/claude/exp/h','/home/claude/exp/feat','/home/claude/exp/u5'); s7=mdl.score(d.nih_med,d.nih_rad); s2=two(d.nih_med,d.nih_rad); YT=d.nih_Y
def full(y,D,p): q=decision_quality(y,D); a=D==1; n=D==-1; return {**q,'present_right':(a&(y==1)).sum()/max(a.sum(),1),'present_share':a.mean(),'absent_wrong':(n&(y==1)).sum()/max(n.sum(),1),'found_or_referred':q['kept_sensitivity'],'ece':np.mean([ece(y[:,j],p[:,j]) for j in range(5)])}
D7=decide(s7,ex['low'],ex['high']); old=full(YT,D7,sigmoid(ex['cal_slope']*s7+ex['cal_intercept'])); RR=[]; g=np.random.default_rng(20261225); by={p:i for p,i in pd.Series(Pv).groupby(Pv).indices.items()}
for t in range(20):
    ix=np.concatenate([by[p] for p in g.permutation(up_)])[:3000]; lo,hi,a,b=limits_for_site(Yn[ix],sV[ix]); D=decide(s2,lo,hi); RR.append(full(YT,D,sigmoid(a*s2+b)))
    if t==0: D0=D; site=dict(low=lo,high=hi,a=a,b=b)
RR=pd.DataFrame(RR); print('U7 system  ',{k:round(float(v),3) for k,v in old.items()}); print('new, mean  ',RR.mean().round(3).to_dict()); print('new, range ',{k:(round(RR[k].min(),3),round(RR[k].max(),3)) for k in RR})
ks=['answered','kept_sensitivity','kept_specificity','error_when_answered']
def f(r): a=decision_quality(YT[r],D0[r]); b=decision_quality(YT[r],D7[r]); return [a[k] for k in ks]+[a[k]-b[k] for k in ks]
ci=patient_bootstrap(d.nih_patient,f,500); pt=f(np.arange(len(YT))); T=pd.DataFrame(dict(name=['new|'+k for k in ks]+['new minus U7|'+k for k in ks],value=pt,lo=ci[0],hi=ci[1])); print(T.round(3).to_string(index=False))
vw=d.nih['View Position'].to_numpy()
for w_ in ('AP','PA'): i=vw==w_; print(w_,'new',{k:round(v,3) for k,v in decision_quality(YT[i],D0[i]).items()},'| U7',{k:round(v,3) for k,v in decision_quality(YT[i],D7[i]).items()})
print('per finding kept sensitivity',[round(float(((D0[:,j]!=-1)&(YT[:,j]==1)).sum()/YT[:,j].sum()),3) for j in range(5)],'answered',[(D0[:,j]!=0).mean().round(3) for j in range(5)])
T.to_csv('/home/claude/results/u8_site_rule.csv',index=False); RR.assign(system='new').to_csv('/home/claude/results/u8_site_rule_draws.csv',index=False); print(old)