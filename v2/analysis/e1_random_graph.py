import sys; sys.path.insert(0,'/home/claude/exp')
from common import *
import copy, collections
rng=np.random.default_rng(20261223)
def mrr(G): return per_query(rankings_from(disease_retrieval(G))).rr.mean()
real=mrr(KG)
# edge inventory used by retrieval
rel_counts=collections.Counter(d.get('relation') for _,_,d in KG.edges(data=True)); print('relations',dict(rel_counts))
used=[(u,v,d['relation']) for u,v,d in KG.edges(data=True) if d.get('relation') in set(POS)|NEG and v in ALL_DISEASES]
print('edges that retrieval can use:',len(used), collections.Counter(r for _,_,r in used))
# (a) direct only = delete all edges
G0=nx.MultiDiGraph(); G0.add_nodes_from(KG.nodes(data=True)); direct=mrr(G0)
# (b) remove one relation type at a time
rm={}
for rel in sorted(set(POS)|NEG):
    G=copy.deepcopy(KG); G.remove_edges_from([(u,v,k) for u,v,k,d in KG.edges(keys=True,data=True) if d.get('relation')==rel]); rm[rel]=mrr(G)
# (c) random graphs: keep every edge's relation, weight and target; replace SOURCE by a random node of the same type as the true source
types=collections.defaultdict(list)
for n,d in KG.nodes(data=True): types[d.get('type')].append(n)
def rand_graph():
    G=nx.MultiDiGraph(); G.add_nodes_from(KG.nodes(data=True))
    for u,v,k,d in KG.edges(keys=True,data=True):
        if d.get('relation') in set(POS)|NEG:
            cand=[n for n in types[KG.nodes[u].get('type')] if n!=v]; u2=cand[rng.integers(len(cand))]
            G.add_edge(u2,v,key=k,**d)
        else: G.add_edge(u,v,key=k,**d)
    return G
rnd=np.array([mrr(rand_graph()) for _ in range(1000)])
p_ge=(np.sum(rnd>=real)+1)/(len(rnd)+1)
print(f'real graph MRR {real:.4f} | direct-only (no edges) {direct:.4f} | remove-one-relation {rm}')
print(f'random graphs n=1000: mean {rnd.mean():.4f} sd {rnd.std():.4f} 2.5%-97.5% [{np.percentile(rnd,2.5):.4f},{np.percentile(rnd,97.5):.4f}]  P(random>=real)={p_ge:.4f}')
pd.DataFrame({'random_graph_mrr':rnd}).to_csv('/home/claude/exp/out/e1_random_graph_mrr.csv',index=False)
json.dump({'real':real,'direct_only':direct,'remove_relation':rm,'random_mean':float(rnd.mean()),'random_sd':float(rnd.std()),'random_p2.5':float(np.percentile(rnd,2.5)),'random_p97.5':float(np.percentile(rnd,97.5)),'p_random_ge_real':float(p_ge),'n_random':1000,'seed':20261223},open('/home/claude/exp/out/e1_summary.json','w'),indent=1)
