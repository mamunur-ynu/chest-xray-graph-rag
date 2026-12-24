"""Makes the four U3 figures. Needs le.py, the feature files and the saved adapter (paths as in up.py); run it in the folder with the CSV files."""
import sys; sys.path.insert(0,'/home/claude/exp')
from le import *
from sklearn.manifold import TSNE
sdm=torch.load('/tmp/vr/adapter.pt',map_location='cpu',weights_only=True)['state_dict']; AD=Ada(); AD.load_state_dict({k.replace('delta','d'):v for k,v in sdm.items() if k.startswith('delta')}); AD.eval()
with torch.no_grad(): L_,sh=AD(XN,LT); AF=torch.nn.functional.normalize(XN+sh,dim=-1).numpy(); LG=L_.numpy()
print('check adapter test AUC',round(macro(TEST,LG[TEST]),4))
FR=XN.numpy(); emb={}
for nm,F_ in(('before',FR),('after',AF)): emb[nm]=TSNE(n_components=2,perplexity=30,init='pca',random_state=0,metric='cosine').fit_transform(F_[VAL])
# number behind the picture: share of the 15 nearest validation neighbours (other patients) with the same label, balanced over classes
pv=split_df.patient.astype(str).to_numpy()[VAL]; kn=[]
for nm,F_ in(('before',FR),('after',AF)):
    s=F_[VAL]@F_[VAL].T; s[pv[:,None]==pv[None,:]]=-9; nb=np.argsort(-s,1)[:,:15]
    for j,c in enumerate(CLASS_NAMES):
        y=Y[VAL,j]; sc=y[nb].mean(1); kn.append(dict(features=nm,finding=c,knn_auc=auc(y,sc)))
KN=pd.DataFrame(kn).pivot(index='finding',columns='features',values='knn_auc')[['before','after']]; print(KN.round(3)); print('mean',KN.mean().round(3).to_dict())
def rel(ids,b=10):
    p=sigmoid(LG[ids]).ravel(); y=Y[ids].ravel(); k=np.minimum((p*b).astype(int),b-1); o=[]
    for i in range(b):
        m=k==i
        if m.sum()>=10: n=m.sum(); f=y[m].mean(); z=1.96; d=1+z*z/n; c=(f+z*z/2/n)/d; h=z*np.sqrt(f*(1-f)/n+z*z/4/n/n)/d; o.append((p[m].mean(),f,c-h,c+h,n))
    return np.array(o)
RV,RT=rel(VAL),rel(TEST); print('val bins\n',RV.round(3)); print('test bins\n',RT.round(3))
H_=pd.read_csv('/home/claude/exp/feat/ft_history.csv'); T1=pd.read_csv('u1_networks.csv'); print(H_.groupby('model').epoch.max())

import os
# plain stand-ins for the drawing helpers
def apply_figure_style():
    import matplotlib as m; m.rcParams.update({'font.size':8,'savefig.dpi':400,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'axes.titlelocation':'left'})
def set_frame(a,s): [x.set_visible(False) for x in a.spines.values()]
def panel_letter(a,t,dx=-.18): a.text(dx,1.02,t,transform=a.transAxes,weight='bold',fontsize=10)
def check_figure(*a,**k): pass
import matplotlib.pyplot as plt, numpy as np, pandas as pd
print('kernel has data:', 'emb' in globals())
os.makedirs('.cache',exist_ok=True)
np.savez('.cache/u3_arrays.npz',before=emb['before'],after=emb['after'],Yval=Y[VAL],RV=RV,RT=RT)
KN.round(4).to_csv('u3_feature_neighbour_auc.csv')
pd.concat([pd.DataFrame(R,columns=['mean_predicted','observed','lo','hi','n']).assign(split=s) for s,R in (('validation',RV),('test',RT))]).to_csv('u3_reliability_bins.csv',index=False)
apply_figure_style()
BL,OR,GR='#1F5FA8','#C8580A','#C9C9C9'
# Shows: fig_feature_map.png: Feature maps: t-SNE of 977 validation images, columns are five findings, rows before and after the adapter. Mean neighbour AUC is 0.754 before and 0.756 after, so the adapter hardly changes the grouping.
# Methods: fig_feature_map.png
# 1. Took the frozen MedCLIP image features of the validation images, and the same features after the saved adapter.
# 2. Made one t-SNE map for each version (cosine distance, perplexity 30, seed 0).
# 3. Marked the images positive for each finding; all other images are grey.
# 4. The number in each panel is the AUC of the share of positive images among the 15 nearest images of other patients, measured in the full features and not on the map.
fig,ax=plt.subplots(2,5,figsize=(7.1,3.5),layout='constrained')
for i,nm in enumerate(('before','after')):
    for j,c in enumerate(CLASS_NAMES):
        a=ax[i,j]; y=Y[VAL,j]>0; E=emb[nm]
        a.scatter(*E[~y].T,s=2.5,c=GR,lw=0,label='without the finding'); a.scatter(*E[y].T,s=5,c=OR,lw=0,label='with the finding')
        a.set_xticks([]); a.set_yticks([]); set_frame(a,'none')
        if i==0: a.set_title(c)
        a.set_xlabel(f'neighbour AUC {KN.loc[c,nm]:.2f}')
    ax[i,0].set_ylabel(('Before adapter','After adapter')[i])
h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='outside lower center',ncols=2,markerscale=2.5)
fig.savefig('fig_feature_map.png'); check_figure(fig,'fig_feature_map.png',final_width_in=7.2,min_pt=7); plt.close(fig)

P=pd.read_csv('per_finding_adapter.csv').sort_values('gain').reset_index(drop=True)
# Shows: fig_findings_reliability.png: Per-finding gain and reliability: left, AUC change by finding; right, observed against predicted rate, validation and test. Cardiomegaly gains 0.33, Atelectasis loses 0.07; test rates lie above predicted.
# Methods: fig_findings_reliability.png
# 1. Left: test AUC of the adapter minus test AUC of zero-shot MedCLIP, for each of the five findings.
# 2. Its bars are 95% intervals from resampling patients.
# 3. Right: pooled the adapter's probabilities over the five findings and cut them into ten equal-width bins; bins with fewer than 10 predictions are left out.
# 4. Its bars are 95% Wilson intervals that treat the pooled predictions as independent, so they are somewhat too narrow.
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,3.1),layout='constrained',gridspec_kw=dict(width_ratios=[1.15,1]))
yy=np.arange(len(P)); a.axvline(0,c='#6B6B6B',lw=.8,ls='--',zorder=0)
a.errorbar(P.gain,yy,xerr=[P.gain-P.gain_lo,P.gain_hi-P.gain],fmt='o',c=BL,ms=5,capsize=2.5,lw=1.3)
a.set_yticks(yy,[f'{f}\n({p} positive)' for f,p in zip(P.finding,P.positives)]); a.set_xlim(-.2,.5); a.set_ylim(-.6,4.6); a.set_xlabel('Test AUC, adapter minus zero-shot'); a.set_title('Gain differs by finding')
b.plot([0,1],[0,1],c='#6B6B6B',lw=.8,ls='--',label='perfect',zorder=0)
for R,c,m,l,d in ((RV,BL,'s','validation',-.006),(RT,OR,'o','test',.006)):
    b.errorbar(R[:,0]+d,R[:,1],yerr=[np.maximum(R[:,1]-R[:,2],0),np.maximum(R[:,3]-R[:,1],0)],fmt=m+'-',c=c,ms=4,capsize=2,lw=1.1,label=l)
b.set_xlim(-.03,1.03); b.set_ylim(-.03,1.03); b.set_xticks(np.arange(0,1.01,.25)); b.set_yticks(np.arange(0,1.01,.25)); b.set_xlabel('Mean predicted probability'); b.set_ylabel('Observed rate of the finding'); b.set_title('Test risk is underestimated'); b.legend(loc='lower right')
panel_letter(a,'a',dx=-.42); panel_letter(b,'b')
fig.savefig('fig_findings_reliability.png'); check_figure(fig,'fig_findings_reliability.png',final_width_in=7.2,min_pt=7); plt.close(fig)

# Shows: fig_learning_curves.png: Learning curves: validation AUC by epoch for five networks, one panel each, three seeds. The curves show how each network trained at its chosen learning rate.
# Methods: fig_learning_curves.png
# 1. Trained each network on the same 3,320 training images with several learning rates and early stopping on validation AUC.
# 2. Kept the learning rate chosen on validation; each thin line is one seed.
# 3. The dot marks the epoch whose weights were kept for that seed.
order=T1[T1.model.isin(H_.model.unique())].sort_values('test_ens',ascending=False)
fig,ax=plt.subplots(1,5,figsize=(7.1,2.3),sharey=True,layout='constrained')
for a,(_,r) in zip(ax,order.iterrows()):
    h=H_[(H_.model==r.model)&np.isclose(H_.lr,r.lr)]; print(r.model,r.lr,h.seed.nunique(),'best val by seed',h.groupby('seed').val_auc.max().round(3).tolist())
    for s,g in h.groupby('seed'):
        a.plot(g.epoch,g.val_auc,c=BL,lw=1,alpha=.7); k=g.val_auc.idxmax(); a.plot(g.epoch[k],g.val_auc[k],'o',c=OR,ms=4)
    a.set_title(r.model.replace('DenseNet121 ','DenseNet121\n').replace('MedCLIP last','MedCLIP\nlast').replace('Small CNN ','Small CNN\n').replace('ViT-B/16 ','ViT-B/16\n')); a.set_xlim(0,16); a.set_xticks([1,5,10,15]); a.grid(axis='y',c='#E6E6E6',lw=.6); a.set_axisbelow(True)
ax[0].set_ylabel('Validation AUC (macro)'); fig.supxlabel('Epoch',fontsize=9)
fig.savefig('fig_learning_curves.png'); check_figure(fig,'fig_learning_curves.png',final_width_in=7.2,min_pt=7); plt.close(fig)

q=pd.read_csv('e1_predeclared_test_per_query.csv'); print(q.groupby('system')[['rr','ap']].agg(['mean','count']).round(4))
W=q.pivot(index='image',columns='system',values=['rr','ap']); pt=split_df.patient.astype(str).to_numpy()[W.index.to_numpy()]
u,inv=np.unique(pt,return_inverse=True); print('queries',len(W),'patients',len(u))
rng=np.random.default_rng(0); wt=rng.multinomial(len(u),np.ones(len(u))/len(u),size=20000)[:,inv]
print(W['ap'].columns.tolist()); PD={}
for m in ('ap','rr'):
    for s in W[m].columns:
        if s!='learned':
            d=(W[m]['learned']-W[m][s]).to_numpy(); bs=(wt@d)/wt.sum(1); PD[m,s]=(d.mean(),*np.percentile(bs,[2.5,97.5])); print(m,'learned -',s,np.round(PD[m,s],3))

D=pd.read_csv('e1_agent_controls_paired.csv'); g=D[D.a=='Graph + agent'].set_index('b')
rows=[('Graph only','the graph alone'),('No graph (direct)','no graph'),('Fixed list by train prevalence (ignores image)','a fixed list that\nignores the image'),('Graph + blind bonus to all 5 targets','the same bonus given\nto all five findings')]
print(g.loc[[r[0] for r in rows],['diff','lo','hi','p']].round(3)); fx=[('MRR',PD['rr','fixed list']),('MAP',PD['ap','fixed list'])]
# Shows: fig_retrieval_audit.png: Retrieval audit: score differences with 95% intervals. Left, graph plus agent against four controls in MRR; it is 0.246 below a blind bonus. Right, corrected ranker minus fixed list: MRR gain unclear, MAP +0.067.
# Methods: fig_retrieval_audit.png
# 1. Left: for 128 test queries with one of the five target findings, took the MRR of the report's graph plus agent system minus the MRR of each control.
# 2. The blind bonus adds the agent's bonus to all five target diseases without looking at any evidence.
# 3. Right: for 146 test queries over 12 diseases, compared a learned ranker that uses no graph with a fixed list by training prevalence; this test was planned in writing before it was run.
# 4. Bars are 95% intervals from resampling patients.
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.7),layout='constrained',gridspec_kw=dict(width_ratios=[1.25,1]))
def fo(ax,vals,labs):
    y=np.arange(len(vals))[::-1]
    for yi,(m,l,h) in zip(y,vals):
        ax.errorbar(m,yi,xerr=[[m-l],[h-m]],fmt='o',c=BL if l>0 or h<0 else '#6B6B6B',mfc=None if l>0 or h<0 else 'white',ms=5,capsize=2.5,lw=1.3)
    ax.axvline(0,c='#6B6B6B',lw=.8,ls='--',zorder=0); ax.set_yticks(y,labs); ax.set_ylim(-.6,len(vals)-.4)
fo(a,[tuple(g.loc[k,['diff','lo','hi']]) for k,_ in rows],[l for _,l in rows]); a.set_xlim(-.35,.2); a.set_xlabel('MRR, graph + agent minus control'); a.set_title('Old system loses to a blind bonus')
fo(b,[v for _,v in fx],['MRR\n(primary)','MAP\n(secondary)']); b.set_xlim(-.1,.12); b.set_xlabel('Learned ranker minus fixed list'); b.set_title('Corrected ranker: MAP gain only')
panel_letter(a,'a',dx=-.5); panel_letter(b,'b',dx=-.25)
fig.savefig('fig_retrieval_audit.png'); check_figure(fig,'fig_retrieval_audit.png',final_width_in=7.2,min_pt=7); plt.close(fig)