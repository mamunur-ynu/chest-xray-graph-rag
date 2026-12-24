import sys,copy,time; sys.path.insert(0,'/home/claude/exp')
from common import *
import torch; from torch import nn
from scipy.stats import rankdata
torch.set_num_threads(1)
C=np.load(H+'class_text_embeddings.npy'); BASE=np.asarray(a['zero_shot_scores'],np.float32)
if BASE.min()>=0 and BASE.max()<=1:
    _p=np.clip(BASE,1e-5,1-1e-5); BL=np.log(_p/(1-_p)).astype(np.float32)
else: BL=((BASE-BASE[TRAIN].mean(0))/np.maximum(BASE[TRAIN].std(0),.01)).astype(np.float32)
def auc(y,s):
    y=y.astype(bool); r=rankdata(s); return (r[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())
def macro(ids,S): return float(np.mean([auc(Y[ids,j],S[:,j]) for j in range(5)]))
XN=torch.tensor(unit_rows(X)); LT=torch.tensor(BL); YT=torch.tensor(Y.astype(np.float32)); CT=torch.tensor(unit_rows(C))
class Lin(nn.Module):
    def __init__(s): super().__init__(); s.fc=nn.Linear(512,5)
    def forward(s,x,l): return s.fc(x),None
class Ada(nn.Module):
    def __init__(s):
        super().__init__(); s.d=nn.Sequential(nn.Linear(512,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,512)); nn.init.zeros_(s.d[-1].weight); nn.init.zeros_(s.d[-1].bias)
    def forward(s,x,l):
        sh=s.d(x); ad=nn.functional.normalize(x+sh,dim=-1); return l+10*((ad-x)@CT.T),sh
def scores(m,ids):
    m.eval()
    with torch.no_grad(): return m(XN[ids],LT[ids])[0].numpy()
def run(M,tr,lr,seed,steps=1560,every=26,pat=8,wd=1e-3):
    torch.manual_seed(seed); g=torch.Generator().manual_seed(seed); m=M(); o=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=wd); crit=nn.BCEWithLogitsLoss()
    tr=torch.as_tensor(tr); best=macro(VAL,scores(m,VAL)) if M is Ada else -1; bs=copy.deepcopy(m.state_dict()); w=n=0; m.train()
    while n<steps:
        for b in torch.randperm(len(tr),generator=g).split(128):
            i=tr[b]; o.zero_grad(set_to_none=True); q,sh=m(XN[i],LT[i]); L=crit(q,YT[i])+(.01*sh.square().mean() if sh is not None else 0); L.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); n+=1
            if n%every==0:
                v=macro(VAL,scores(m,VAL)); m.train()
                if v>best+1e-5: best=v; bs=copy.deepcopy(m.state_dict()); w=0
                else: w+=1
                if w>=pat: n=steps
            if n>=steps: break
    m.load_state_dict(bs); return best,m
