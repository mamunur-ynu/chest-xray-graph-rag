# =====================================================================================
# pipeline.py - Part 2 (Md Fahim) and Part 3 (Md Imamul Hasan) in one readable file.
#
# What happens, in order:
#   2.1 check the inputs      2.2 train the small adapter    2.3 graph evidence
#   2.4 evidence-checking agent   2.5 choose mixing weights on VALIDATION
#   2.6 explanations          3.1 test metrics + bootstrap   3.2 retrieval test
#   3.3 example cases         3.4 predictions + failures     3.5 plots + report
#   3.6 final safety checks and a zip file
#
# The same code runs inside the Kaggle notebook (notebooks/Chest_XRay_GraphRAG_Final_Team.ipynb).
# It expects the Part 1 files to be loaded already (X, Y, LABELS, KG, CLASS_EMB, split_df ...).
# Rule used everywhere: choose things on VALIDATION, look at TEST only to report.
# =====================================================================================
# %% Part 2.1 - Validate inputs and preserve the selected baseline
import os, json, math, copy, warnings, hashlib, platform, time
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import networkx as nx
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
warnings.resetwarnings()

def write_json(data, path):
    """Save a Python dictionary or list to a JSON file."""
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
# A fixed random seed. It makes every run give the same numbers.
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(4, os.cpu_count() or 1))
# Use the GPU if there is one, otherwise the CPU.
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = Path(OUT_DIR) / 'verified_evaluation'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = [str(x) for x in CLASS_NAMES]
# Y = true labels (0 or 1) of the 5 diseases. X = image vectors from the frozen MedCLIP.
Y = np.asarray(LABELS, dtype=np.int64)
X = np.asarray(IMG_EMB, dtype=np.float32)
BASELINE = np.asarray(ZS_SCORES, dtype=np.float32).copy()  # The exact selected Part 1 scores, including CLAHE.
# Find which rows belong to train, validation and test.
SPLITS = split_df['split'].astype(str).str.lower().to_numpy()
TRAIN, VAL, TEST = [np.flatnonzero(SPLITS == s) for s in ('train', 'val', 'test')]
assert len(TRAIN) and len(VAL) and len(TEST), 'Train, validation and test splits are all required.'
assert X.shape[0] == Y.shape[0] == len(split_df)
assert BASELINE.shape == Y.shape == (len(X), len(CLASS_NAMES))
assert np.isfinite(X).all() and np.isfinite(BASELINE).all()
assert set(np.unique(Y)) <= {0, 1}, 'Apply the documented uncertainty policy in Part 1.'
if 'patient' not in split_df:
    split_df['patient'] = split_df['Path'].str.extract(r'(patient\d+)', expand=False)
assert split_df['patient'].notna().all(), 'Patient IDs are required to check leakage and bootstrap uncertainty.'
patient_sets = [set(split_df.iloc[idx]['patient']) for idx in (TRAIN, VAL, TEST)]
# Safety check: one patient must never be in two splits (no leakage).
assert not any(patient_sets[i] & patient_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))), 'Patient leakage between splits.'
BASELINE_SETTING = str(SCORE_METHOD) + (' + CLAHE' if USE_CLAHE else '')
if 'ALL_SCORES' in globals() and BASELINE_SETTING in ALL_SCORES:
    np.testing.assert_allclose(BASELINE, ALL_SCORES[BASELINE_SETTING], rtol=1e-5, atol=1e-7)

def macro_auc(y, scores):
    """Average AUC over the labels. AUC tells how well the scores put real positives above real negatives (0.5 = coin flip, 1.0 = perfect). A label with only one class is skipped."""
    values = [roc_auc_score(y[:, j], scores[:, j]) for j in range(y.shape[1]) if np.unique(y[:, j]).size == 2]
    return float(np.mean(values)) if values else float('nan')

def unit_rows(a):
    """Make every row (vector) have length 1, so that a dot product is the cosine similarity."""
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)

def sigmoid(a):
    """Turn any number into a value between 0 and 1."""
    return 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))

def baseline_logits(scores):
    """Turn the baseline scores into logits (the numbers before the sigmoid). The ranking of the images does not change."""
    if scores.min() >= 0 and scores.max() <= 1:
        p = np.clip(scores, 1e-5, 1 - 1e-5)
        return np.log(p / (1 - p)).astype(np.float32)
    # Raw cosine scores have no probability interpretation; this monotone transform preserves their ranking.
    sd = np.maximum(scores[TRAIN].std(0), .01)
    return ((scores - scores[TRAIN].mean(0)) / sd).astype(np.float32)

print('Selected Part 1 baseline:', BASELINE_SETTING)
print('Images:', {s: int((SPLITS == s).sum()) for s in ('train', 'val', 'test')})
# Test metrics are intentionally computed only after validation choices are frozen.

# %% Part 2.2 - Train a residual multilabel adapter; select the checkpoint on validation only
class ResidualAdapter(nn.Module):
    """The only part we train. It learns a small shift for the image vector and turns the shift into a small change of the label scores. At the start the shift is zero, so the adapter starts exactly equal to the frozen baseline."""
    def __init__(self, image_dim, text_embeddings):
        """Set up the layers or the settings of this class."""
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(image_dim, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, image_dim))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer('class_text', torch.as_tensor(unit_rows(text_embeddings), dtype=torch.float32))
    def forward(self, images, original_logits):
        """Run the model once. Returns the label scores (logits); the two adapter models also return the shift."""
        normalized = nn.functional.normalize(images, dim=-1)
        shift = self.delta(normalized)
        adapted = nn.functional.normalize(normalized + shift, dim=-1)
        correction = 10.0 * ((adapted - normalized) @ self.class_text.T)
        return original_logits + correction, shift

# Create the adapter and put the data on the device.
adapter = ResidualAdapter(X.shape[1], CLASS_EMB).to(DEVICE)
base_logits = baseline_logits(BASELINE)
xt = torch.as_tensor(X[TRAIN], device=DEVICE)
lt = torch.as_tensor(base_logits[TRAIN], device=DEVICE)
yt = torch.as_tensor(Y[TRAIN], dtype=torch.float32, device=DEVICE)
xv = torch.as_tensor(X[VAL], device=DEVICE)
lv = torch.as_tensor(base_logits[VAL], device=DEVICE)
# AdamW is the optimizer. lr = learning rate = size of each step.
optimizer = torch.optim.AdamW(adapter.parameters(), lr=2e-4, weight_decay=1e-3)
# BCE handles independent positive and negative labels, including all-negative images.
criterion = nn.BCEWithLogitsLoss()
best_adapter_auc = macro_auc(Y[VAL], BASELINE[VAL])
best_adapter_epoch = 0
best_state = copy.deepcopy(adapter.state_dict())
training_history = []
wait_epochs = 0
generator = torch.Generator().manual_seed(SEED)
# Train for at most 30 epochs. One epoch = one pass over all training images.
for epoch in range(1, 31):
    adapter.train()
    order = torch.randperm(len(TRAIN), generator=generator)
    total_loss = 0.0
    for ids in order.split(128):
        ids = ids.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits, shift = adapter(xt[ids], lt[ids])
        # Loss = how wrong the scores are + a small penalty for a big shift.
        loss = criterion(logits, yt[ids]) + .01 * shift.square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        # Change the weights a little in the direction that lowers the loss.
        optimizer.step()
        total_loss += float(loss.detach()) * len(ids)
    adapter.eval()
    with torch.no_grad():
        validation_scores = torch.sigmoid(adapter(xv, lv)[0]).cpu().numpy()
    value = macro_auc(Y[VAL], validation_scores)
    training_history.append({'epoch': epoch, 'train_BCE_plus_regularization': total_loss / len(TRAIN), 'validation_macro_AUC': value})
    # Keep the best epoch by VALIDATION AUC. The test set is never used to choose.
    if value > best_adapter_auc + 1e-5:
        best_adapter_auc, best_adapter_epoch = value, epoch
        best_state = copy.deepcopy(adapter.state_dict())
        wait_epochs = 0
    else:
        wait_epochs += 1
    # Stop early if validation has not improved for 6 epochs.
    if wait_epochs >= 6:
        break
adapter.load_state_dict(best_state)
adapter.eval()
ADAPTER_SCORES = np.zeros_like(BASELINE)
with torch.no_grad():
    for start in range(0, len(X), 256):
        end = min(start + 256, len(X))
        bx = torch.as_tensor(X[start:end], device=DEVICE)
        bl = torch.as_tensor(base_logits[start:end], device=DEVICE)
        ADAPTER_SCORES[start:end] = torch.sigmoid(adapter(bx, bl)[0]).cpu().numpy()
if best_adapter_epoch == 0:
    ADAPTER_SCORES = BASELINE.copy()  # Validation rejected adaptation; preserve the exact original baseline.
pd.DataFrame(training_history).to_csv(RESULTS_DIR / 'adapter_training.csv', index=False)
torch.save({'state_dict': {k: v.cpu() for k, v in best_state.items()}, 'epoch': best_adapter_epoch, 'classes': CLASS_NAMES}, RESULTS_DIR / 'adapter.pt')
print('Adapter selected epoch:', best_adapter_epoch, '| validation AUC:', round(best_adapter_auc, 4))

# %% Part 2.3 - Signed relation-aware graph evidence; no untrained GAT
NODE_NAMES = [str(n) for n in NODE_LIST]
NODE_INDEX = {n: i for i, n in enumerate(NODE_NAMES)}
assert len(NODE_NAMES) == len(set(NODE_NAMES)) == len(KG)
assert all(n in KG for n in NODE_NAMES)
assert set(CLASS_NAMES) <= set(NODE_NAMES)
# Cosine similarity between every image and the text of every graph node.
NODE_SIM = unit_rows(X) @ unit_rows(NODE_TXT_EMB).T
# Label-free scaling fitted to TRAIN images only. These are evidence scores, not disease probabilities.
node_center = NODE_SIM[TRAIN].mean(0)
node_scale = np.maximum(NODE_SIM[TRAIN].std(0), .01)
NODE_EVIDENCE = sigmoid((NODE_SIM - node_center) / node_scale)
# "indicates" = strong support. "co_occurs_with" = weak support. "excludes" can only lower a score.
POSITIVE_RELATIONS = {'indicates': 1.0, 'co_occurs_with': .15}
NEGATIVE_RELATIONS = {'excludes', 'rules_out'}
CONTEXT_RELATIONS = {'differential_diagnosis', 'located_in'}
# Keep edge direction. Differential diagnoses are context, never positive evidence for each other.
incoming_support = {c: [] for c in CLASS_NAMES}
for u, v, data in KG.edges(data=True):
    relation = data.get('relation', '')
    if v in incoming_support and relation in POSITIVE_RELATIONS:
        weight = float(data.get('weight', 1)) * POSITIVE_RELATIONS[relation]
        incoming_support[v].append((u, relation, weight))

all_diseases = sorted(n for n in NODE_NAMES if KG.nodes[n].get('type') == 'disease' and n not in {'No Finding', 'Support Devices'})
assert len(all_diseases) > 5, 'Retrieval must include distractors beyond the five target labels.'

def graph_scores_for_nodes(nodes=None):
    """Score the 5 diseases from the graph: half from the disease node itself and half from the finding nodes that support it. Strong "excludes" evidence can only lower a score."""
    scores = np.zeros_like(BASELINE)
    for j, disease in enumerate(CLASS_NAMES):
        direct = NODE_EVIDENCE[:, NODE_INDEX[disease]]
        support = [(u, w) for u, rel, w in incoming_support[disease] if nodes is None or u in nodes]
        if support:
            weights = np.array([w for _, w in support], dtype=np.float32)
            evidence = NODE_EVIDENCE[:, [NODE_INDEX[u] for u, _ in support]]
            scores[:, j] = .5 * direct + .5 * (evidence @ weights / weights.sum())
        else:
            scores[:, j] = direct
        for u, v, data in KG.in_edges(disease, data=True):
            if data.get('relation') in NEGATIVE_RELATIONS and (nodes is None or u in nodes):
                # Only strong counter-evidence can reduce a score; exclusion edges never increase it.
                strength = np.maximum(NODE_EVIDENCE[:, NODE_INDEX[u]] - .8, 0) / .2
                scores[:, j] *= 1 - .25 * strength
    return np.clip(scores, 0, 1)

# Graph scores for all images.
GRAPH_SCORES = graph_scores_for_nodes()

def graph_retrieve(idx, top_seeds=4, max_hops=2):
    """Start at the graph nodes most similar to the image and walk along the edges (at most max_hops steps). For every node keep the best path found."""
    allowed_seed_ids = [i for i, n in enumerate(NODE_NAMES) if KG.nodes[n].get('type') in {'finding', 'disease'}]
    seed_ids = sorted(allowed_seed_ids, key=lambda i: -float(NODE_SIM[idx, i]))[:top_seeds]
    queue = deque((NODE_NAMES[i], 0, [], 1.0) for i in seed_ids)
    best_paths = {}
    while queue:
        node, hop, edges, path_weight = queue.popleft()
        previous = best_paths.get(node)
        if previous is not None and (len(previous['path']) < len(edges) or (len(previous['path']) == len(edges) and previous['path_weight'] >= path_weight)):
            continue
        best_paths[node] = {'node': node, 'path': edges, 'path_weight': path_weight,
                            'similarity': float(NODE_SIM[idx, NODE_INDEX[node]]),
                            'type': KG.nodes[node].get('type'),
                            'seed_only': not edges}
        if hop >= max_hops:
            continue
        visited_names = {e['source'] for e in edges} | {node}
        for _, target, data in KG.out_edges(node, data=True):
            rel = data.get('relation', '')
            if rel not in set(POSITIVE_RELATIONS) | NEGATIVE_RELATIONS | CONTEXT_RELATIONS or target in visited_names:
                continue
            edge = {'source': node, 'relation': rel, 'target': target,
                    'verified': bool(data.get('verified', False)), 'source_reference': data.get('source', '')}
            weight = path_weight * float(data.get('weight', 1))
            queue.append((target, hop + 1, edges + [edge], weight))
    return {'seeds': [NODE_NAMES[i] for i in seed_ids], 'nodes': best_paths}

# %% Part 2.4 - Actual evidence checks, per-candidate conflicts, and effective second retrieval

def conflicting(a, b):
    """True if the graph says that one of the two nodes excludes the other."""
    if a == b:
        return False
    return any(data.get('relation') in NEGATIVE_RELATIONS
               for u, v in ((a, b), (b, a)) for data in (KG.get_edge_data(u, v) or {}).values())

def accept_compatible(candidates, max_nodes=8):
    """Keep candidate nodes one by one (at most max_nodes), but skip a node that conflicts with a node we already kept."""
    accepted = []
    rejected = []
    for candidate in candidates:
        if any(conflicting(candidate['node'], x['node']) for x in accepted):
            rejected.append({'node': candidate['node'], 'reason': 'explicit KG exclusion with accepted node'})
        elif len(accepted) < max_nodes:
            accepted.append(candidate)
    return accepted, rejected

def verification_state(idx, retrieval, visual_positive):
    """Check every disease: which finding nodes support it, which contradict it, and which predicted diseases stay "unresolved"."""
    nodes = retrieval['nodes']
    positives = set(visual_positive)
    support, contradictions = {}, {}
    for disease in CLASS_NAMES:
        direct_findings = [u for u, rel, w in incoming_support[disease]
                           if rel == 'indicates' and u in nodes and NODE_EVIDENCE[idx, NODE_INDEX[u]] >= .6]
        counter = [n for n in nodes if conflicting(n, disease) and NODE_EVIDENCE[idx, NODE_INDEX[n]] >= .8]
        support[disease] = direct_findings
        contradictions[disease] = counter
    return {'visual_positive': sorted(positives), 'supporting_findings': support,
            'counter_evidence': contradictions,
            'unresolved': sorted(d for d in positives if not support[d] or contradictions[d])}

def validation_thresholds(y, scores):
    """For every label choose the score cut-off that gives the best F1 on the validation set. The test set is never used here."""
    thresholds = []
    for j in range(y.shape[1]):
        if not y[:, j].any():
            thresholds.append(float('inf'))
            continue
        if y[:, j].all():
            thresholds.append(float('-inf'))
            continue
        p, r, t = precision_recall_curve(y[:, j], scores[:, j])
        f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
        # Highest threshold among exact ties, to avoid an unnecessary positive prediction.
        best = np.flatnonzero(np.isclose(f, f.max(), atol=1e-12, rtol=0))[-1]
        thresholds.append(float(t[best]))
    return np.array(thresholds)

VISUAL_THRESHOLDS = validation_thresholds(Y[VAL], ADAPTER_SCORES[VAL])

def agent_evidence(idx):
    """The evidence-checking agent for ONE image: retrieve evidence, check it, search again if something is unresolved, then give every disease a gate between 0 and 1."""
    visual_positive = [c for j, c in enumerate(CLASS_NAMES) if ADAPTER_SCORES[idx, j] >= VISUAL_THRESHOLDS[j]]
    retrieval = graph_retrieve(idx, top_seeds=4, max_hops=2)
    check = verification_state(idx, retrieval, visual_positive)
    rounds = [{'round': 1, 'top_seeds': 4, 'max_hops': 2, 'node_count': len(retrieval['nodes']), 'unresolved': check['unresolved']}]
    if check['unresolved']:
        retrieval = graph_retrieve(idx, top_seeds=8, max_hops=3)
        check = verification_state(idx, retrieval, visual_positive)  # Recompute using the NEW evidence.
        rounds.append({'round': 2, 'top_seeds': 8, 'max_hops': 3, 'node_count': len(retrieval['nodes']),
                       'unresolved': check['unresolved']})
    candidates = sorted(retrieval['nodes'].values(), key=lambda x: (-float(NODE_EVIDENCE[idx, NODE_INDEX[x['node']]]), x['node']))
    accepted, rejected = accept_compatible(candidates)
    # Soft gate: finding support and visual/graph agreement permit fusion; contradictions downweight it.
    gates = []
    for j, disease in enumerate(CLASS_NAMES):
        finding_supported = bool(check['supporting_findings'][disease])
        agrees = (ADAPTER_SCORES[idx, j] >= VISUAL_THRESHOLDS[j]) == (GRAPH_SCORES[idx, j] >= .5)
        gate = (1.0 if finding_supported else .25) * (1.0 if agrees else .5)
        if check['counter_evidence'][disease]:
            gate *= .25
        gates.append(gate)
    return {'image_index': int(idx), 'image_path': str(split_df.iloc[idx]['abs_path']),
            'rounds': rounds, 'retrieval': retrieval, 'verification': check,
            'accepted_candidates': accepted, 'rejected_candidates': rejected, 'gates': gates}

# Run the agent on every image and keep its full trace.
AGENT_RECORDS = [agent_evidence(i) for i in range(len(X))]
AGENT_GATES = np.array([r['gates'] for r in AGENT_RECORDS], dtype=np.float32)
# Predictions use the final retrieval, not stale round-1 evidence. Direct semantic scores remain available for every label.
FINAL_RETRIEVAL_GRAPH = np.zeros_like(BASELINE)
for j, disease in enumerate(CLASS_NAMES):
    direct = NODE_EVIDENCE[:, NODE_INDEX[disease]]
    for idx, rec in enumerate(AGENT_RECORDS):
        selected = [(u, w) for u, rel, w in incoming_support[disease] if u in rec['retrieval']['nodes']]
        if selected:
            support = sum(NODE_EVIDENCE[idx, NODE_INDEX[u]] * w for u, w in selected) / sum(w for u, w in selected)
            value = .5 * direct[idx] + .5 * support
        else:
            value = direct[idx]
        if rec['verification']['counter_evidence'][disease]:
            value *= .75
        FINAL_RETRIEVAL_GRAPH[idx, j] = value
print('Agent second-round retrievals:', sum(len(r['rounds']) == 2 for r in AGENT_RECORDS))

# %% Part 2.5 - Freeze validation-selected fusion weights; preserve nested ablations
# Mixing weights to try. 0.0 means "ignore the graph".
FUSION_GRID = (0.0, .025, .05, .1, .2, .35, .5)
fusion_rows = []

def choose_fusion(base, graph, gates, name):
    """Try each mixing weight on VALIDATION and keep the best one. A weight of 0 means the graph did not help."""
    best_alpha, best_value = 0.0, macro_auc(Y[VAL], base[VAL])
    chosen = base.copy()
    for alpha in FUSION_GRID:
        trial = base + alpha * gates * (graph - base)
        value = macro_auc(Y[VAL], trial[VAL])
        fusion_rows.append({'variant': name, 'alpha': alpha, 'validation_macro_AUC': value})
        if value > best_value + 1e-5:
            best_alpha, best_value, chosen = alpha, value, trial
    return chosen, best_alpha

# In our run validation chose weight 0.0, so the graph does not change the scores.
GRAPH_ONLY_SCORES, graph_alpha = choose_fusion(BASELINE, GRAPH_SCORES, 1.0, 'MedCLIP + Graph')
ADAPTER_GRAPH_SCORES, adapter_graph_alpha = choose_fusion(ADAPTER_SCORES, GRAPH_SCORES, 1.0, 'MedCLIP + Adapter + Graph')
# Beta=0 equals the preceding ablation, making incremental agent contributions identifiable.
AGENT_TARGET = ADAPTER_SCORES + .5 * AGENT_GATES * (FINAL_RETRIEVAL_GRAPH - ADAPTER_SCORES)
FULL_SCORES, agent_beta = choose_fusion(ADAPTER_GRAPH_SCORES, AGENT_TARGET, 1.0, 'Full agent workflow')
# The 5 versions we compare. Each one adds one more part.
VARIANTS = {
    'MedCLIP (selected Part 1)': BASELINE,
    'MedCLIP + Graph': GRAPH_ONLY_SCORES,
    'MedCLIP + Adapter': ADAPTER_SCORES,
    'MedCLIP + Adapter + Graph': ADAPTER_GRAPH_SCORES,
    'Full agent workflow': FULL_SCORES,
}
THRESHOLDS = {name: validation_thresholds(Y[VAL], scores[VAL]) for name, scores in VARIANTS.items()}
pd.DataFrame(fusion_rows).to_csv(RESULTS_DIR / 'validation_fusion_search.csv', index=False)
print('Validation-selected fusion:', {'graph_alpha': graph_alpha, 'adapter_graph_alpha': adapter_graph_alpha, 'agent_beta': agent_beta})

# %% Part 2.6 - Evidence-grounded explanations with honest attribution and optional checked LLM rewriting
try:
    saved_samples = json.loads((Path(OUT_DIR) / 'sample_outputs_10.json').read_text())
except FileNotFoundError:
    saved_samples = []
SAMPLE_BY_PATH = {s['image_path']: s for s in saved_samples}

def heatmap_for_path(path):
    """Find the saved Grad-CAM heat-map file of this image. Returns None if there is none."""
    sample = SAMPLE_BY_PATH.get(path, {})
    for key in ('heatmap_png', 'heatmap_npy'):
        candidate = sample.get(key)
        if candidate and Path(candidate).exists():
            return candidate
    return None

def explanation_payload(idx):
    """Collect everything an explanation may use: predicted labels, candidate knowledge, unresolved checks and the warnings."""
    record = AGENT_RECORDS[idx]
    predictions = [c for j, c in enumerate(CLASS_NAMES) if FULL_SCORES[idx, j] >= THRESHOLDS['Full agent workflow'][j]]
    allowed = record['accepted_candidates']
    return {'image_index': int(idx), 'predicted_labels': predictions,
            'candidate_knowledge': [{'node': x['node'], 'path': x['path'], 'seed_only': x['seed_only']} for x in allowed],
            'unresolved_checks': record['verification']['unresolved'],
            'baseline_heatmap': heatmap_for_path(record['image_path']),
            'attribution_scope': 'Heatmap explains the frozen MedCLIP zero-shot prediction, not the adapter or graph agent.',
            'predictive_graph_weights': {'graph_alpha':graph_alpha,'adapter_graph_alpha':adapter_graph_alpha,'agent_beta':agent_beta},
            'caution': 'KG relations are unverified medical background; retrieved findings are hypotheses, not observations in the X-ray.'}

def template_explanation(payload):
    """Write the explanation text from a fixed template. No language model is used."""
    lines = ['Research prototype only; not for clinical use.',
             'Model-supported labels: ' + (', '.join(payload['predicted_labels']) or 'No target label crossed its validation-selected threshold.'),
             'Candidate knowledge (not confirmed visual findings):']
    for item in payload['candidate_knowledge']:
        path = ' ; '.join(f"{e['source']} -[{e['relation']}]-> {e['target']}" for e in item['path']) or 'direct semantic retrieval; no traversed edge'
        lines.append(f"- {item['node']}: {path}")
    lines += ['Unresolved checks: ' + (', '.join(payload['unresolved_checks']) or 'none under this heuristic check'),
              payload['attribution_scope'], payload['caution'],
              'Validation-selected predictive graph weights: ' + json.dumps(payload['predictive_graph_weights'])]
    return '\n'.join(lines)

# No credentials are embedded. External calls are opt-in; templates remain a complete, reproducible default.
ENABLE_LLM = bool(globals().get('ENABLE_LLM', False))

def optional_llm_explanation(payload):
    """Optionally let a language model reword the text. It is OFF by default. If anything goes wrong, the template text is used."""
    if not ENABLE_LLM:
        return template_explanation(payload), 'template'
    key = os.environ.get('GROQ_API_KEY', '')
    if not key:
        try:
            from kaggle_secrets import UserSecretsClient
            key = UserSecretsClient().get_secret('GROQ_API_KEY')
        except Exception:
            pass
    if not key:
        return template_explanation(payload), 'template_missing_secret'
    try:
        from openai import OpenAI
        # No ground-truth labels or original patient reports are sent.
        client = OpenAI(api_key=key, base_url='https://api.groq.com/openai/v1', timeout=30, max_retries=1)
        prompt = ('Rewrite the supplied research evidence as plain language. Do not assert that a retrieved finding was observed. '
                  'Return JSON with only predicted_labels (copy exactly), candidate_nodes (copy exactly), '
                  'and summary (at most 120 words). Preserve uncertainty and research-only language.\n' + json.dumps(payload))
        response = client.chat.completions.create(model=os.environ.get('GROQ_MODEL', 'llama-3.3-70b-versatile'),
            messages=[{'role': 'user', 'content': prompt}], temperature=0, max_tokens=350,
            response_format={'type': 'json_object'})
        parsed = json.loads(response.choices[0].message.content)
        expected_nodes = [x['node'] for x in payload['candidate_knowledge']]
        if parsed['predicted_labels'] != payload['predicted_labels'] or parsed['candidate_nodes'] != expected_nodes:
            raise ValueError('LLM changed the supplied label or evidence inventory')
        # Keep the checked template as the authoritative evidence record. Free text is explicitly unvalidated.
        text = template_explanation(payload) + '\n\nOptional LLM wording (not independently fact-checked):\n' + str(parsed['summary'])
        return text, 'llm_inventory_checked_free_text_unvalidated'
    except Exception as exc:
        print('LLM rewrite unavailable:', type(exc).__name__)
        return template_explanation(payload), 'template_api_or_validation_failure'

# %% Part 3.1 - Frozen test diagnosis metrics, per-label supports, and patient bootstrap uncertainty

def diagnosis_metrics(y, scores, thresholds):
    """Macro AUC, F1, precision and recall for one set of scores and thresholds."""
    predicted = (scores >= thresholds).astype(int)
    return {'AUC': macro_auc(y, scores), 'F1': float(f1_score(y, predicted, average='macro', zero_division=0)),
            'Precision': float(precision_score(y, predicted, average='macro', zero_division=0)),
            'Recall': float(recall_score(y, predicted, average='macro', zero_division=0))}

metric_rows = []
for name, scores in VARIANTS.items():
    for split_name, ids in [('validation', VAL), ('test', TEST)]:
        for j, disease in enumerate(CLASS_NAMES):
            yp = scores[ids, j] >= THRESHOLDS[name][j]
            yt = Y[ids, j]
            metric_rows.append({'split': split_name, 'variant': name, 'class': disease,
                'AUC': float(roc_auc_score(yt, scores[ids, j])) if np.unique(yt).size == 2 else np.nan,
                'F1': float(f1_score(yt, yp, zero_division=0)),
                'Precision': float(precision_score(yt, yp, zero_division=0)),
                'Recall': float(recall_score(yt, yp, zero_division=0)),
                'positive_images': int(yt.sum()), 'negative_images': int(len(yt)-yt.sum()),
                'threshold': float(THRESHOLDS[name][j])})
        metric_rows.append({'split': split_name, 'variant': name, 'class': 'MACRO',
                           **diagnosis_metrics(Y[ids], scores[ids], THRESHOLDS[name])})
DIAGNOSIS = pd.DataFrame(metric_rows)
DIAGNOSIS.to_csv(RESULTS_DIR / 'diagnosis_metrics.csv', index=False)
TEST_SUMMARY = DIAGNOSIS[(DIAGNOSIS['split'] == 'test') & (DIAGNOSIS['class'] == 'MACRO')].copy()
print(TEST_SUMMARY[['variant','AUC','F1','Precision','Recall']].to_string(index=False))
# Same sampled patient clusters for every variant: paired CIs, no test-driven selection.
# Bootstrap: draw the test PATIENTS again and again (with replacement) to see how much a number can move.
bootstrap_reps = int(globals().get('BOOTSTRAP_REPS', 2000))
patients = split_df.iloc[TEST]['patient'].to_numpy()
unique_patients = np.unique(patients)
patient_rows = {p: np.flatnonzero(patients == p) for p in unique_patients}
rng = np.random.default_rng(SEED)
boot = {name: [] for name in VARIANTS}
for _ in range(bootstrap_reps):
    rows = np.concatenate([patient_rows[p] for p in rng.choice(unique_patients, size=len(unique_patients), replace=True)])
    for name, scores in VARIANTS.items():
        boot[name].append(diagnosis_metrics(Y[TEST][rows], scores[TEST][rows], THRESHOLDS[name]))
ci_rows = []
base_name = next(iter(VARIANTS))
for name in VARIANTS:
    for metric in ('AUC','F1'):
        values = np.array([x[metric] for x in boot[name]])
        base_values = np.array([x[metric] for x in boot[base_name]])
        ci_rows.append({'variant': name, 'metric': metric, 'low_95': float(np.nanpercentile(values,2.5)),
                        'high_95': float(np.nanpercentile(values,97.5)),
                        'paired_delta_low_95': float(np.nanpercentile(values-base_values,2.5)),
                        'paired_delta_high_95': float(np.nanpercentile(values-base_values,97.5)),
                        'bootstrap_unit':'patient','bootstrap_reps':bootstrap_reps})
pd.DataFrame(ci_rows).to_csv(RESULTS_DIR / 'patient_bootstrap_ci.csv', index=False)
print('PATIENT BOOTSTRAP 95%% INTERVALS (test, %d resamples of patients)' % bootstrap_reps)
print(pd.DataFrame(ci_rows)[['variant', 'metric', 'low_95', 'high_95', 'paired_delta_low_95', 'paired_delta_high_95']].round(4).to_string(index=False))

# %% Part 3.2 - Retrieval among all pathology labels, including distractors
# Full graph score: direct semantics plus incoming positive support, minus strong exclusion.
DISEASE_RETRIEVAL = np.zeros((len(X), len(all_diseases)), dtype=np.float32)
for j, disease in enumerate(all_diseases):
    direct = NODE_EVIDENCE[:, NODE_INDEX[disease]]
    positive = [(u, float(d.get('weight',1)) * POSITIVE_RELATIONS[d.get('relation')])
                for u, _, d in KG.in_edges(disease, data=True) if d.get('relation') in POSITIVE_RELATIONS]
    DISEASE_RETRIEVAL[:, j] = direct
    if positive:
        DISEASE_RETRIEVAL[:, j] = .5 * direct + .5 * sum(NODE_EVIDENCE[:, NODE_INDEX[u]] * w for u,w in positive) / sum(w for u,w in positive)
    for u, _, data in KG.in_edges(disease, data=True):
        if data.get('relation') in NEGATIVE_RELATIONS:
            DISEASE_RETRIEVAL[:,j] *= 1 - .25 * np.maximum(NODE_EVIDENCE[:,NODE_INDEX[u]]-.8,0)/.2

# Rank the 12 diseases for every image (graph only).
GRAPH_RANKINGS = [sorted(all_diseases, key=lambda n: (-float(DISEASE_RETRIEVAL[i, all_diseases.index(n)]), n)) for i in range(len(X))]
# Same ranking, but the agent changes the score when a finding supports or contradicts a disease.
AGENT_RANKINGS = []
for i in range(len(X)):
    rec = AGENT_RECORDS[i]
    def ranking_score(disease):
        """Retrieval score of one disease for this image. The agent adds a bonus when a finding supports the disease and a penalty when something contradicts it."""
        value = float(DISEASE_RETRIEVAL[i, all_diseases.index(disease)])
        if disease in CLASS_NAMES:
            if rec['verification']['supporting_findings'][disease]: value += .1
            if rec['verification']['counter_evidence'][disease]: value -= .2
        return value
    AGENT_RANKINGS.append(sorted(all_diseases, key=lambda n: (-ranking_score(n), n)))

def retrieval_metrics(rankings, ids):
    """Retrieval scores over the images that have at least one target disease: MRR, MAP and Hit@1, Hit@3, Hit@5. Images without a target disease are counted and left out."""
    hits = {1: [], 3: [], 5: []}
    rr = []
    ap = []
    excluded = 0
    for i in ids:
        relevant = {CLASS_NAMES[j] for j in range(len(CLASS_NAMES)) if Y[i,j] == 1}
        if not relevant:
            excluded += 1
            continue
        ranking = rankings[i]
        # Missing relevant labels count as misses; never remove them from the denominator.
        positions = sorted(ranking.index(c)+1 for c in relevant if c in ranking)
        rr.append(1 / positions[0] if positions else 0)
        ap.append(sum((k+1)/position for k,position in enumerate(positions)) / len(relevant))
        for k in hits: hits[k].append(float(bool(set(ranking[:k]) & relevant)))
    return {'queries':len(rr),'excluded_no_target_positive':excluded,'candidate_pathologies':len(all_diseases),
            'MRR':float(np.mean(rr)), 'MAP':float(np.mean(ap)), **{f'Hit@{k}':float(np.mean(v)) for k,v in hits.items()}}
RETRIEVAL = pd.DataFrame([{'variant': name, **retrieval_metrics(rankings, TEST)} for name, rankings in [('Graph',GRAPH_RANKINGS),('Agent evidence reranking',AGENT_RANKINGS)]])
RETRIEVAL.to_csv(RESULTS_DIR / 'retrieval_metrics.csv', index=False)
print(RETRIEVAL.to_string(index=False))

# %% Part 3.3 - Qualitative cases selected without looking at test outcomes
# Prefer the already exported ten sample cases; this makes existing heatmaps useful without inventing missing images.
# Choose the example images from the saved sample list, not from the test results.
path_index = {str(path): int(i) for i,path in enumerate(split_df['abs_path'])}
qual_ids = list(dict.fromkeys(path_index[s['image_path']] for s in saved_samples if s['image_path'] in path_index and path_index[s['image_path']] in set(TEST)))[:10]
if not qual_ids: qual_ids = list(TEST[:10])
qualitative = []
figure_status = []
for i in qual_ids:
    payload = explanation_payload(i)
    text, source = optional_llm_explanation(payload)
    # Ground truth is saved separately, and is never an input to explanation generation or the optional LLM.
    truth = [c for j,c in enumerate(CLASS_NAMES) if Y[i,j]]
    qualitative.append({'image_index':int(i),'image_path':str(split_df.iloc[i]['abs_path']),
                         'explanation':text,'source':source,'payload':payload,'ground_truth_evaluation_only':truth})
    entry = {'image_index':int(i),'original_xray_available':False,'baseline_overlay_available':False,'figure':None}
    path = str(split_df.iloc[i]['abs_path'])
    sample = SAMPLE_BY_PATH.get(path,{})
    image = None
    if Path(path).is_file() and 'load_xray' in globals():
        _, original_image = load_xray(path, USE_CLAHE)
        image = np.asarray(original_image)
        entry['original_xray_available'] = True
    overlay = sample.get('heatmap_png')
    if overlay and Path(overlay).is_file():
        entry['baseline_overlay_available'] = True
    if image is not None or entry['baseline_overlay_available']:
        from PIL import Image
        cols = 2 if image is not None and entry['baseline_overlay_available'] else 1
        fig, axes = plt.subplots(1, cols, figsize=(6*cols, 5), squeeze=False)
        pos = 0
        if image is not None:
            axes[0,pos].imshow(image, cmap='gray'); axes[0,pos].set_title('Original X-ray'); pos += 1
        if entry['baseline_overlay_available']:
            axes[0,pos].imshow(Image.open(overlay)); axes[0,pos].set_title('Frozen MedCLIP attribution only')
        for ax in axes.flat: ax.axis('off')
        fig.suptitle('Research prototype - no verified lesion localization')
        fig.tight_layout()
        image_out = RESULTS_DIR / f'case_{i}_baseline_attribution.png'
        fig.savefig(image_out,dpi=120); plt.close(fig)
        entry['figure'] = image_out.name
    figure_status.append(entry)
write_json(qualitative, RESULTS_DIR/'qualitative_cases.json')
write_json(figure_status, RESULTS_DIR/'qualitative_status.json')
print('Qualitative cases:',len(qualitative),'| cached overlays:',sum(x['baseline_overlay_available'] for x in figure_status),
      '| original X-rays:',sum(x['original_xray_available'] for x in figure_status))

# %% Part 3.4 - Per-image predictions and explicit failure analysis
prediction_rows = []
failures = []
for i in TEST:
    row = {'image_index':int(i),'image_path':str(split_df.iloc[i]['abs_path']),
           'ground_truth_evaluation_only':json.dumps({c:int(Y[i,j]) for j,c in enumerate(CLASS_NAMES)})}
    for name,scores in VARIANTS.items():
        row[name+'_scores'] = json.dumps(dict(zip(CLASS_NAMES,map(float,scores[i]))))
        row[name+'_predictions'] = json.dumps([c for j,c in enumerate(CLASS_NAMES) if scores[i,j]>=THRESHOLDS[name][j]])
    prediction_rows.append(row)
    pred = FULL_SCORES[i] >= THRESHOLDS['Full agent workflow']
    wrong = [c for j,c in enumerate(CLASS_NAMES) if pred[j] != Y[i,j]]
    if wrong:
        failures.append({'image_index':int(i),'incorrect_labels':wrong,'trace':AGENT_RECORDS[i]})
pd.DataFrame(prediction_rows).to_csv(RESULTS_DIR/'test_predictions.csv',index=False)
write_json(failures, RESULTS_DIR/'failure_cases.json')
write_json([AGENT_RECORDS[i] for i in TEST], RESULTS_DIR/'agent_traces_test.json')

# %% Part 3.5 - Plots and a report generated from the measured results
fig, ax = plt.subplots(figsize=(11,5))
x = np.arange(len(TEST_SUMMARY))
ax.bar(x-.18,TEST_SUMMARY['AUC'],.36,label='Macro AUC')
ax.bar(x+.18,TEST_SUMMARY['F1'],.36,label='Macro F1')
ax.set_xticks(x,TEST_SUMMARY['variant'],rotation=18,ha='right'); ax.set_ylim(0,1)
ax.set_ylabel('Test score'); ax.legend(); fig.tight_layout()
fig.savefig(RESULTS_DIR/'ablation.png',dpi=140); plt.close(fig)
# Use pandas CSV text in the generated report: no optional tabulate dependency.
final_row = TEST_SUMMARY[TEST_SUMMARY['variant']=='Full agent workflow'].iloc[0]
base_row = TEST_SUMMARY[TEST_SUMMARY['variant']==base_name].iloc[0]
delta = float(final_row['AUC']-base_row['AUC'])
ci = next(x for x in ci_rows if x['variant']=='Full agent workflow' and x['metric']=='AUC')
description = ('higher' if delta > 0 else 'lower' if delta < 0 else 'equal')
summary = f'''# Verified cached-feature evaluation

Baseline: {BASELINE_SETTING}. Part 1's exact selected ZS_SCORES are preserved.
Train / validation / test: {len(TRAIN)} / {len(VAL)} / {len(TEST)} images, with disjoint patients.
The frozen backbone is never retrained here. The residual multilabel adapter uses training labels only.
Adapter epoch, graph fusion weights, and every classification threshold are selected on validation only.
Five ablations separate adapter, graph and agent contributions. Zero fusion weights mean that validation rejected that addition.

## Test diagnosis results
```csv
{TEST_SUMMARY[['variant','AUC','F1','Precision','Recall']].to_csv(index=False)}```
The full model's macro AUC is {description} than the selected baseline by {abs(delta):.4f}.
The paired patient-bootstrap 95% interval for the AUC difference is [{ci['paired_delta_low_95']:.4f}, {ci['paired_delta_high_95']:.4f}].
This descriptive result is not a guarantee of generalization. No test-set result is used for model selection.

## Retrieval results
```csv
{RETRIEVAL.to_csv(index=False)}```
Relevance is defined only for the five labelled target diseases. Other pathologies are distractors, not adjudicated negatives.
Queries with no positive target label are excluded and counted explicitly. Missing relevant labels count as misses.
These are pathology-label retrieval metrics, not validation of factual graph paths or report retrieval.

## Explanation and agent checks
The agent is a deterministic evidence workflow, not an autonomous LLM planner.
Second-round retrieval widens seeds and depth and recomputes support, contradictions and final evidence.
Untrained GAT parameters, false IoU measurements and unconditional seed acceptance have been removed.
Retrieved signs are candidate medical knowledge; they are never described as observed X-ray findings.
Ground-truth labels are stored separately for evaluation and are never passed to explanations.
Optional LLM wording is disabled by default. An enabled LLM can still make errors even if its evidence inventory is checked.

## Limits
- The graph's existing edges are unverified, and the graph is small.
- Validation tuning can overfit; a larger external cohort is needed.
- Pretraining overlap with CheXpert is possible and has not been independently ruled out.
- Cached Grad-CAM explains only the frozen baseline, not the adapter or graph agent. No lesion localization score is claimed.
- Original X-rays available for {sum(x['original_xray_available'] for x in figure_status)} qualitative cases; cached overlays available for {sum(x['baseline_overlay_available'] for x in figure_status)}.
- Image-report retrieval and clinical explanation quality require separate evaluation; they are not established by these metrics.
- {len(failures)}/{len(TEST)} test images have at least one full-model binary label error.

Research prototype only; not for clinical use.
'''
(RESULTS_DIR/'evaluation_report.md').write_text(summary)
config_out = {'seed':SEED,'device':DEVICE,'baseline_setting':BASELINE_SETTING,'adapter_epoch':best_adapter_epoch,
    'graph_alpha':graph_alpha,'adapter_graph_alpha':adapter_graph_alpha,'agent_beta':agent_beta,
    'n_train':len(TRAIN),'n_val':len(VAL),'n_test':len(TEST),'bootstrap_reps':bootstrap_reps,
    'baseline_sha256':hashlib.sha256(BASELINE.tobytes()).hexdigest(),'classes':CLASS_NAMES,
    'thresholds':{name:[float(v) if np.isfinite(v) else ('always_negative' if v>0 else 'always_positive') for v in values] for name,values in THRESHOLDS.items()},
    'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'torch':torch.__version__},
    'llm_enabled':ENABLE_LLM,'clinical_use':False}
write_json(config_out, RESULTS_DIR/'config.json')

# %% Part 3.6 - Regression checks and reproducible archive
# Final safety checks: the baseline was not changed and all scores are valid numbers.
assert np.array_equal(BASELINE,np.asarray(ZS_SCORES,dtype=np.float32)), 'Baseline was changed.'
for name,scores in VARIANTS.items():
    assert scores.shape == Y.shape and np.isfinite(scores).all(), name
    assert macro_auc(Y[VAL],scores[VAL]) + 1e-7 >= macro_auc(Y[VAL],BASELINE[VAL]), name
for record in AGENT_RECORDS:
    accepted_names = [x['node'] for x in record['accepted_candidates']]
    assert len(accepted_names) == len(set(accepted_names))
    assert not any(conflicting(a,b) for i,a in enumerate(accepted_names) for b in accepted_names[i+1:])
    recomputed = verification_state(record['image_index'],record['retrieval'],record['verification']['visual_positive'])
    assert recomputed == record['verification'], 'Stale consistency check.'
# Confirm the inventory spans more than five labels and all target labels.
assert set(CLASS_NAMES) <= set(all_diseases) and len(all_diseases) > 5
# Explicit conflict regression: cannot accept No Finding plus an excluded pathology in a batch.
if 'No Finding' in KG:
    excluded = next((c for c in CLASS_NAMES if conflicting('No Finding',c)),None)
    if excluded:
        accepted,rejected = accept_compatible([{'node':'No Finding'},{'node':excluded}])
        assert len(accepted)==1 and len(rejected)==1
# No API credentials or raw patient reports are written to this export.
import shutil
# Pack all result files into one zip file.
archive_path = shutil.make_archive(str(Path(OUT_DIR).parent/'verified_results'),'zip',RESULTS_DIR)
print('VERIFIED PIPELINE COMPLETE:',archive_path)
