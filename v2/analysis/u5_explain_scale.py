"""U5 analysis: run after u4_case_rag.py in the same session. Needs the output files of upgrade_u5_explain_scale.ipynb and u5_lib.py.
The drawing cell uses the figure helpers of the Claude Science plugin."""
import os
print('kernel kept U4 objects:', 'WB' in globals())
U='/home/claude/exp/u5/'; import u5_lib as u5
mz=np.load(U+'u5_medclip.npz'); meta=pd.read_csv(U+'nih_test_meta.csv'); FN=unit_rows(mz['nih'])
im={n:i for i,n in enumerate(meta['Image Index'])}; k=[(j,im[n]) for j,n in enumerate(up.nih['Image Index']) if n in im]; o_=unit_rows(up.M['med_nih'])
print('NIH test',FN.shape,'patients',meta['Patient ID'].nunique(),'in earlier sample',len(k),'min cosine with earlier features',(o_[[a for a,_ in k]]*FN[[b for _,b in k]]).sum(1).min())
r_c=np.load(U+'u5_rad_chexpert.npz')['feat'].astype(np.float32); rrz=np.load(U+'u5_rad_reports.npz'); assert (rrz['study']==rp.study.to_numpy()).all(); r_r=rrz['feat'].astype(np.float32)
prt={'CLS':slice(0,768),'mean patch':slice(768,1536)}
def prep(f,kind,ref=None):
    ps=[prt[kind]] if kind!='both' else list(prt.values()); g=np.concatenate([unit_rows(f[:,p]) for p in ps],1); 
    if ref is None: mu=g[TRAIN].mean(0); ref=(mu,np.sqrt(((g[TRAIN]-mu)**2).sum(1).mean()))
    return (g-ref[0])/ref[1],ref
SEL=[]
for kind in ('CLS','mean patch','both'):
    G,ref=prep(r_c,kind); GR,_=prep(r_r,kind,ref)
    for l2 in (.01,.1,1):
        W,b=fitw(G[TRAIN],Y[TRAIN],l2); SEL.append(('A labels',kind,l2,m5(VAL,G[VAL]@W+b)))
        W,b=fitw(GR[DB],RB[DB][:,:5],l2); SEL.append(('B reports',kind,l2,m5(VAL,G[VAL]@W+b)))
SEL=pd.DataFrame(SEL,columns=['model','feature','l2','val_auc']); print(SEL.pivot_table(index=['model','feature'],columns='l2',values='val_auc').round(4))
SEL.to_csv('u5_raddino_validation.csv',index=False)

# %%
S2=[]; keepW={}
for kind in ('CLS','mean patch','both'):
    G,ref=prep(r_c,kind); GR,_=prep(r_r,kind,ref)
    for l2 in (.1,1,3,10,30,100):
        W,b=fitw(G[TRAIN],Y[TRAIN],l2); S2.append(('A',kind,l2,m5(VAL,G[VAL]@W+b))); keepW['A',kind,l2]=(W,b)
        W,b=fitw(GR[DB],RB[DB],l2); S2.append(('B',kind,l2,m5(VAL,G[VAL]@W+b))); keepW['B',kind,l2]=(W,b)
S2=pd.DataFrame(S2,columns=['model','feature','l2','val_auc']); print(S2.pivot_table(index=['model','feature'],columns='l2',values='val_auc').round(4)); S2.to_csv('u5_raddino_validation.csv',index=False)
bA_=S2[S2.model=='A'].sort_values('val_auc').iloc[-1]; bB_=S2[S2.model=='B'].sort_values('val_auc').iloc[-1]; bM_=S2[(S2.model=='B')&(S2.feature=='mean patch')].sort_values('val_auc').iloc[-1]; print(bA_.tolist(),bB_.tolist(),bM_.tolist())
def rad(which,f,cols=slice(None)):
    r={'A':bA_,'B':bB_,'M':bM_}[which]; _,ref=prep(r_c,r.feature); g,_=prep(f,r.feature,ref); W,b=keepW['A' if which=='A' else 'B',r.feature,r.l2]; return (g@W+b)[:,cols]
RA_t,RB_t=rad('A',r_c[TRAIN]),rad('B',r_c[TRAIN])
medAB=lambda x:(zs(x@WA+bA,a_t)+zs((x@WB+bB)[:,:5],b_t[:,:5]))/2
radAB=lambda f:(zs(rad('A',f),RA_t)+zs(rad('B',f)[:,:5],RB_t[:,:5]))/2
mv,rv=medAB(Xa[VAL]),radAB(r_c[VAL]); print('VAL MedCLIP A+B',round(m5(VAL,mv),4),'RAD A+B',round(m5(VAL,rv),4),'both encoders',round(m5(VAL,(mv+rv)/2),4))
import pickle; np.savez(C_+'u5_rad.npz',WB=keepW['B',bB_.feature,bB_.l2][0],WM=keepW['B','mean patch',bM_.l2][0])

# %%
sdm=torch.load('/tmp/vr/adapter.pt',map_location='cpu',weights_only=True)['state_dict']; AD=Ada(); AD.load_state_dict({k.replace('delta','d'):v for k,v in sdm.items() if k.startswith('delta')}); AD.eval()
C5=unit_rows(C); nt=np.load(H+'normal_text_embedding.npy').ravel(); sc_=float(up.M['med_logit_scale']); zlog=lambda x:up.zs(x,C5,nt,sc_).astype(np.float32)
def adp(x):
    with torch.no_grad(): return AD(torch.tensor(x),torch.tensor(zlog(x)))[0].numpy()
print('check adapter',round(up.mac(YT_,adp(X_[TEST])),4))
# ---- 1. heat maps
names=mz['box_names']; bx,MK=u5.load_boxes(U,names); pid=dict(zip(meta['Image Index'],meta['Patient ID'].astype(str))); bx['patient']=bx.image.map(pid); bi=bx.i.to_numpy(); fj=np.array([CLASS_NAMES.index(f) for f in bx.finding]); print(bx.finding.value_counts().to_dict(),'patients',bx.patient.nunique(),'box share',MK.mean((1,2)).mean().round(3))
G7=mz['box_grid'].astype(np.float32); xb=unit_rows(mz['box_feat']); g12=np.load(U+'u5_rad_boxes.npz')['grid'].astype(np.float32)
cam=lambda W: u5.up128(np.einsum('nhwd,nd->nhw',G7[bi],W[:,fj].T))
xt=torch.tensor(xb[bi],requires_grad=True); lz=sc_*(xt@torch.tensor(C5).T-(xt@torch.tensor(nt))[:,None]); lo_=AD(xt,lz)[0]; gr=torch.autograd.grad(lo_[torch.arange(len(bi)),torch.tensor(fj)].sum(),xt)[0].numpy()
WM=keepW['B','mean patch',bM_.l2][0]; MP={'Report probe (B)':cam(WB),'Label probe (A)':cam(WA),'Zero-shot MedCLIP':cam((C5-nt[None]).T),'Our adapter':u5.up128(np.einsum('nhwd,nd->nhw',G7[bi],gr)),'RAD-DINO report probe':u5.up128(np.einsum('ndhw,nd->nhw',g12[bi],WM[:,fj].T))}
HT={k:u5.hits(M_,MK) for k,M_ in MP.items()}; EN={k:u5.energy(M_,MK) for k,M_ in MP.items()}
# baselines, always leaving out the patient's own images
Mb=MP['Report probe (B)']; nr=(Mb-Mb.mean((1,2),keepdims=True))/Mb.std((1,2),keepdims=True); pa=bx.patient.to_numpy(); BM=np.zeros_like(Mb); BB=np.zeros_like(Mb); SH=np.zeros(len(bx)); rg=np.random.default_rng(20261224); hot=Mb.reshape(len(Mb),-1).argmax(1)
for i in range(len(bx)):
    o=np.flatnonzero((fj==fj[i])&(pa!=pa[i])); BM[i]=nr[o].mean(0); BB[i]=MK[o].mean(0); SH[i]=MK[i].reshape(-1)[hot[o]].mean()
HT.update({'Baseline: mean map':u5.hits(BM,MK),'Baseline: usual box place':u5.hits(BB,MK),'Shuffled patients':SH,'Random point':MK.mean((1,2))})
uu,iv=np.unique(pa,return_inverse=True); W8=np.random.default_rng(20261223).multinomial(len(uu),np.ones(len(uu))/len(uu),size=5000)[:,iv]
def m3(v): return np.mean([v[bx.finding==f].mean() for f in u5.F3])
def b3(v): return np.mean([(W8[:,s]@v[s])/W8[:,s].sum(1) for s in ((bx.finding==f).to_numpy() for f in u5.F3)],0)
R1=[]
for k,v in HT.items():
    b=b3(v); R1.append(dict(map=k,hit=m3(v),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5),**{f:v[bx.finding==f].mean() for f in u5.F3},energy_ratio=m3(EN[k]) if k in EN else np.nan))
R1=pd.DataFrame(R1); print(R1.round(3).to_string(index=False)); R1.to_csv('u5_pointing.csv',index=False); D1=[]
for a_n,b_n in (('Report probe (B)','Baseline: mean map'),('Report probe (B)','Baseline: usual box place'),('Report probe (B)','Shuffled patients'),('Report probe (B)','Zero-shot MedCLIP'),('Report probe (B)','Our adapter'),('RAD-DINO report probe','Report probe (B)'),('RAD-DINO report probe','Baseline: usual box place')):
    d=HT[a_n]-HT[b_n]; b=b3(d); D1.append(dict(a=a_n,b=b_n,diff=m3(d),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
D1=pd.DataFrame(D1); print(D1.round(3).to_string(index=False)); D1.to_csv('u5_pointing_diffs.csv',index=False)
# ---- 3/4. AUC
YL=np.stack([meta['Finding Labels'].str.split('|').map(lambda l:n in l) for n in NL],1).astype(int); GN=meta['Patient ID'].astype(str).to_numpy(); r_n=np.load(U+'u5_rad_nih.npz')['feat'].astype(np.float32); print('NIH positives',dict(zip(NL,YL.sum(0))))
def allm(x,f): 
    q_=dict(zero=zlog(x),adapter=adp(x),A=x@WA+bA,B=(x@WB+bB)[:,:5],AB=medAB(x),RAD_A=rad('A',f),RAD_B=rad('B',f)[:,:5],RAD_AB=radAB(f)); q_['both']=(q_['AB']+q_['RAD_AB'])/2; return q_
PAIRS=[('adapter','zero'),('B','A'),('AB','A'),('RAD_B','B'),('RAD_AB','AB'),('both','AB'),('both','adapter')]
def auct(ds,y,g,Q,n):
    v=[]; gg=up.groups(g); r=np.random.default_rng(20261223)
    for _ in range(n):
        i=np.concatenate([gg[z_] for z_ in r.integers(0,len(gg),len(gg))]); v.append([up.mac(y[i],Q[k][i]) for k in Q])
    v=np.array([q_ for q_ in v if q_[0] is not None],float); ks=list(Q); o=[dict(data=ds,kind='AUC',name=k,value=up.mac(y,Q[k]),lo=np.percentile(v[:,j],2.5),hi=np.percentile(v[:,j],97.5)) for j,k in enumerate(ks)]
    return o+[dict(data=ds,kind='difference',name=f'{a_} - {b_}',value=up.mac(y,Q[a_])-up.mac(y,Q[b_]),lo=np.percentile(v[:,ks.index(a_)]-v[:,ks.index(b_)],2.5),hi=np.percentile(v[:,ks.index(a_)]-v[:,ks.index(b_)],97.5)) for a_,b_ in PAIRS]
QT=allm(X_[TEST],r_c[TEST]); QN=allm(FN,r_n); R5=auct('CheXpert test',YT_,GP,QT,2000); print(pd.DataFrame(R5).round(4).to_string(index=False),flush=True)
R5+=auct('NIH test list',YL,GN,QN,400); new=~meta['Image Index'].isin(up.nih['Image Index']).to_numpy(); R5+=auct('NIH, not in earlier sample',YL[new],GN[new],{k:v[new] for k,v in QN.items()},200)
R5=pd.DataFrame(R5); print(R5[R5.data!='CheXpert test'].round(4).to_string(index=False)); R5.to_csv('u5_auc.csv',index=False)
# ---- 5. retrieval with RAD-DINO
P12=rad('B',r_r[DB]); sR=P12.std(0); Sr=unit_rows(rad('B',r_c[TEST])/sR)@unit_rows(P12/sR).T; oR=np.argsort(-Sr,1)[:,:100]; Er=evid(Sr,oR,100,10); er_=perq(Er); em=perq((Er+Ec)/2)
for nm,v in (('RAD-DINO cases',er_),('both encoders cases',em)):
    d=v['MAP']-SY['Case retrieval (100 reports)']['MAP']; b=(wt@d)/wt.sum(1); print(nm,{k:round(x.mean(),3) for k,x in v.items()},'MAP minus MedCLIP cases',d.mean().round(3),np.percentile(b,[2.5,97.5]).round(3))
np.savez(C_+'u5_maps.npz',G=np.array(['x']),**{'hit_'+k:v for k,v in HT.items()})

# %%
exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7)); BLU,ORA,GRY='#1F5FA8','#C8580A','#6B6B6B'
# Shows: fig_u5_explain_scale.png: Heat maps and encoders: left, share of heat-map peaks inside the radiologist's box by finding; right, macro AUC of five models on two test sets. The average of both encoders is highest, 0.877 on CheXpert and 0.808 on NIH.
# Methods: fig_u5_explain_scale.png
# 1. Left: for 457 NIH images with boxes drawn by radiologists, checked if the hottest point of each model's map falls inside the box for that finding.
# 2. The usual box place is the point that most often lies in the boxes of other patients; it does not look at the image.
# 3. Right: macro AUC of five findings on 202 CheXpert test images and on the 25,596 images of the official NIH test list.
# 4. The two-encoder model averages linear models on MedCLIP and RAD-DINO features, each trained on labels and on report text.
# 5. Bars are 95% intervals from resampling patients.
fig,(a,b)=plt.subplots(1,2,figsize=(7.1,3.5),layout='constrained')
ms=[('Zero-shot MedCLIP','Zero-shot MedCLIP',GRY,'s','white'),('Our adapter','With our adapter',BLU,'o',BLU),('Baseline: usual box place','Usual box place (no image)',ORA,'D','white')]
for j,f in enumerate(u5.F3[::-1]):
    s=(bx.finding==f).to_numpy()
    for k,(m,l,c,mk,fc) in enumerate(ms):
        v=HT[m]; bs=(W8[:,s]@v[s])/W8[:,s].sum(1); lo,hi=np.percentile(bs,[2.5,97.5]); y=v[s].mean(); a.errorbar(y,j+(1-k)*.22,xerr=[[max(y-lo,0)],[max(hi-y,0)]],fmt=mk,c=c,mfc=fc,ms=5,capsize=2,lw=1.2,label=l if j==0 else None)
a.set_yticks(range(3),[f'{f}\n({(bx.finding==f).sum()} images)' for f in u5.F3[::-1]]); a.set_ylim(-.5,2.5); a.set_xlim(-.05,1.05); a.set_xticks(np.arange(0,1.01,.25)); a.set_xlabel('Heat-map peak inside the box, share'); a.set_title('Heat maps: right place only for the heart')
nmx=[('both','Two encoders,\nlabels + reports'),('B','MedCLIP, reports'),('RAD_B','RAD-DINO, reports'),('adapter','Our adapter'),('zero','Zero-shot MedCLIP')]
for ds,c,mk,o,l in (('CheXpert test',BLU,'o',.13,'CheXpert (202 images)'),('NIH test list',ORA,'s',-.13,'NIH (25,596 images)')):
    r=R5[(R5.data==ds)&(R5.kind=='AUC')].set_index('name')
    for i,(k,_) in enumerate(nmx[::-1]): q_=r.loc[k]; b.errorbar(q_.value,i+o,xerr=[[q_.value-q_.lo],[q_.hi-q_.value]],fmt=mk,c=c,ms=5,capsize=2,lw=1.2,label=l if i==0 else None)
b.set_yticks(range(5),[n for _,n in nmx[::-1]]); b.set_ylim(-.5,4.5); b.set_xlim(.65,.92); b.set_xticks([.65,.7,.75,.8,.85,.9]); b.set_xlabel('Macro AUC, test'); b.set_title('Averaging two encoders is best')
for ax in (a,b): ax.grid(axis='x',c='#E6E6E6',lw=.6); ax.set_axisbelow(True); ax.legend(loc='upper center',bbox_to_anchor=(.42,-.2),ncols=1)
panel_letter(a,'a',dx=-.3); panel_letter(b,'b',dx=-.3)
fig.savefig('fig_u5_explain_scale.png'); check_figure(fig,'fig_u5_explain_scale.png',final_width_in=7.2,min_pt=7); plt.close(fig)