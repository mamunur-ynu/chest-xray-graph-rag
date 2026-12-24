# Analysis for PreDeclared_Plan_Backbone_NIH_Robustness.md
import sys; sys.path.insert(0,'/home/claude/exp')
import le; from le import *
FD='/home/claude/exp/feat/'
B=np.load(FD+'features_biomedclip.npz'); M=np.load(FD+'features_medclip.npz',allow_pickle=True); nih=pd.read_csv(FD+'nih_meta.csv'); rowsC=pd.read_csv(FD+'chexpert_rows.csv')
assert (rowsC['Path'].to_numpy()==split_df['Path'].to_numpy()).all()
pt=split_df.patient.astype(str).to_numpy(); pT=pt[TEST]
def groups(p): u=np.unique(p); return [np.flatnonzero(p==z) for z in u]
def boot(p,f,n=2000,seed=20261223):
    g=groups(p); r=np.random.default_rng(seed); o=[]
    for _ in range(n):
        q=np.concatenate([g[z] for z in r.integers(0,len(g),len(g))]); v=f(q)
        if v is not None: o.append(v)
    return np.percentile(np.array(o),[2.5,97.5],axis=0)
def mac(y,s): return None if (y.sum(0).min()==0 or (1-y).sum(0).min()==0) else np.mean([auc(y[:,j],s[:,j]) for j in range(y.shape[1])])
def zs(img,ct,nt,scale): c=img@ct.T; return scale*(c-(img@nt)[:,None])
