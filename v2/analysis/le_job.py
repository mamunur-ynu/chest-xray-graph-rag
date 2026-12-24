from le import *
pt=split_df.patient.astype(str).to_numpy(); up=np.unique(pt[TRAIN])
def job(t):
    f,s=t; p=np.random.default_rng(1000+s).permutation(up)[:max(1,round(f*len(up)))]; tr=TRAIN[np.isin(pt[TRAIN],p)]; out=[]
    for nm,M in(('linear probe',Lin),('adapter',Ada)):
        r=[(*run(M,tr,lr,s),lr) for lr in(2e-4,1e-3,5e-3)]; b,m,lr=max(r,key=lambda z:z[0]); S=scores(m,TEST); out.append((nm,f,s,len(tr),lr,b,macro(TEST,S),S))
    return out
