# Common loader + numpy replica of the project's graph retrieval (Part 2.3 / 3.2 of pipeline.py). No torch needed.
import json, numpy as np, pandas as pd, networkx as nx
H='/home/claude/exp/h/'
a=np.load(H+'image_embeddings.npz',allow_pickle=True)
split_df=pd.read_csv(H+'splits.csv')
CLASS_NAMES=list(map(str,a['class_names'])); Y=np.asarray(a['labels'],dtype=np.int64)
X=np.asarray(a['embeddings'],dtype=np.float32)
SPLITS=split_df['split'].astype(str).to_numpy()
TRAIN=np.flatnonzero(SPLITS=='train'); VAL=np.flatnonzero(SPLITS=='val'); TEST=np.flatnonzero(SPLITS=='test')
NODE_LIST=[x['node'] for x in json.load(open(H+'kg_node_index.json'))]
NODE_TXT=np.load(H+'kg_node_medclip_text.npy')
KG=nx.node_link_graph(json.load(open(H+'chest_kg.json')),edges='edges')
def unit_rows(m):
    m=np.asarray(m,dtype=np.float32); return m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-8)
def sigmoid(v): return 1/(1+np.exp(-np.clip(v,-30,30)))
POS={'indicates':1.0,'co_occurs_with':.15}; NEG={'excludes','rules_out'}; CTX={'differential_diagnosis','located_in'}
NODE_NAMES=[str(n) for n in NODE_LIST]; NODE_INDEX={n:i for i,n in enumerate(NODE_NAMES)}
NODE_SIM=unit_rows(X)@unit_rows(NODE_TXT).T
_c=NODE_SIM[TRAIN].mean(0); _s=np.maximum(NODE_SIM[TRAIN].std(0),.01)
NODE_EVIDENCE=sigmoid((NODE_SIM-_c)/_s)
ALL_DISEASES=sorted(n for n in NODE_NAMES if KG.nodes[n].get('type')=='disease' and n not in {'No Finding','Support Devices'})
def disease_retrieval(G, evidence=NODE_EVIDENCE, diseases=ALL_DISEASES):
    """Graph-only disease score for every image, for any graph G (same rule as pipeline.py)."""
    out=np.zeros((len(evidence),len(diseases)),dtype=np.float32)
    for j,d in enumerate(diseases):
        direct=evidence[:,NODE_INDEX[d]]
        pos=[(u,float(dd.get('weight',1))*POS[dd.get('relation')]) for u,_,dd in G.in_edges(d,data=True) if dd.get('relation') in POS]
        out[:,j]=direct
        if pos:
            out[:,j]=.5*direct+.5*sum(evidence[:,NODE_INDEX[u]]*w for u,w in pos)/sum(w for u,w in pos)
        for u,_,dd in G.in_edges(d,data=True):
            if dd.get('relation') in NEG:
                out[:,j]*=1-.25*np.maximum(evidence[:,NODE_INDEX[u]]-.8,0)/.2
    return out
def rankings_from(scores, diseases=ALL_DISEASES):
    return [sorted(diseases,key=lambda n:(-float(scores[i,diseases.index(n)]),n)) for i in range(len(scores))]
def per_query(rankings, ids=TEST):
    rows=[]
    for i in ids:
        rel={CLASS_NAMES[j] for j in range(5) if Y[i,j]==1}
        if not rel: continue
        pos=sorted(rankings[i].index(c)+1 for c in rel if c in rankings[i])
        r=rankings[i]
        rows.append({'image':int(i),'patient':str(split_df['patient'].iloc[i]),'rr':1/pos[0] if pos else 0.0,
                     'hit1':float(bool(set(r[:1])&rel)),'hit3':float(bool(set(r[:3])&rel)),'hit5':float(bool(set(r[:5])&rel))})
    return pd.DataFrame(rows)
