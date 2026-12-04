# %% Part 4 - Extra experiments: algorithm comparison, hyper-parameter sweep, seeds, longer training, ablation, calibration
# Same protocol as Part 2: train on the TRAIN patients only, choose every setting on VALIDATION, report TEST once.
# Everything here uses the frozen MedCLIP image features. Nothing here changes the Part 2 or Part 3 results.
import time
from torch import nn

EX_DIR = RESULTS_DIR
XT_ALL = torch.as_tensor(X, device=DEVICE)                       # frozen image features (all images)
LT_ALL = torch.as_tensor(base_logits, device=DEVICE)              # zero-shot logits (all images)
YT_ALL = torch.as_tensor(Y.astype(np.float32), device=DEVICE)     # labels (all images)
TR_T = torch.as_tensor(TRAIN, device=DEVICE)


class LinearProbe(nn.Module):
    """Linear classifier from scratch on the normalised frozen features."""
    def __init__(self):
        """Set up the layers or the settings of this class."""
        super().__init__()
        self.fc = nn.Linear(X.shape[1], len(CLASS_NAMES))
    def forward(self, images, original_logits):
        """Run the model once. Returns the label scores (logits); the two adapter models also return the shift."""
        return self.fc(nn.functional.normalize(images, dim=-1))


class MLPProbe(nn.Module):
    """Two-layer MLP classifier from scratch on the normalised frozen features."""
    def __init__(self, hidden, dropout=.1):
        """Set up the layers or the settings of this class."""
        super().__init__()
        self.net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, len(CLASS_NAMES)))
    def forward(self, images, original_logits):
        """Run the model once. Returns the label scores (logits); the two adapter models also return the shift."""
        return self.net(nn.functional.normalize(images, dim=-1))


class ZeroShotPlusLinear(nn.Module):
    """Zero-shot logits plus a linear correction that starts at zero (a residual, but not through the text vectors)."""
    def __init__(self):
        """Set up the layers or the settings of this class."""
        super().__init__()
        self.fc = nn.Linear(X.shape[1], len(CLASS_NAMES))
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias)
    def forward(self, images, original_logits):
        """Run the model once. Returns the label scores (logits); the two adapter models also return the shift."""
        return original_logits + self.fc(nn.functional.normalize(images, dim=-1))


class AdapterH(nn.Module):
    """Same residual adapter as Part 2, with a changeable hidden size and dropout."""
    def __init__(self, hidden=128, dropout=.1):
        """Set up the layers or the settings of this class."""
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, X.shape[1]))
        nn.init.zeros_(self.delta[-1].weight); nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer('class_text', torch.as_tensor(unit_rows(CLASS_EMB), dtype=torch.float32))
    def forward(self, images, original_logits):
        """Run the model once. Returns the label scores (logits); the two adapter models also return the shift."""
        normalized = nn.functional.normalize(images, dim=-1)
        shift = self.delta(normalized)
        adapted = nn.functional.normalize(normalized + shift, dim=-1)
        return original_logits + 10.0 * ((adapted - normalized) @ self.class_text.T), shift


def n_params(model):
    """Count the trainable numbers (parameters) of a model."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def predict_all(model):
    """Run a model on all images and return probabilities between 0 and 1."""
    model.eval()
    out = model(XT_ALL, LT_ALL)
    logits = out[0] if isinstance(out, tuple) else out
    return torch.sigmoid(logits).cpu().numpy()


def train_run(make, lr, epochs=30, patience=8, seed=42, shift_w=0.0, batch=128):
    """Train one model. The best epoch is chosen by validation macro AUC. Returns a summary, all-image scores and the curve."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = make().to(DEVICE)
    # AdamW is the optimizer. lr = learning rate = size of each step.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    best_auc, best_state, best_epoch, wait, curve = -1.0, None, 0, 0, []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids in torch.randperm(len(TRAIN), generator=gen).split(batch):
            rows = TR_T[ids.to(DEVICE)]
            optimizer.zero_grad(set_to_none=True)
            out = model(XT_ALL[rows], LT_ALL[rows])
            logits, shift = out if isinstance(out, tuple) else (out, None)
            # Loss = how wrong the scores are + a small penalty for a big shift.
            loss = criterion(logits, YT_ALL[rows])
            if shift is not None and shift_w > 0:
                loss = loss + shift_w * shift.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # Change the weights a little in the direction that lowers the loss.
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        val_auc = macro_auc(Y[VAL], predict_all(model)[VAL])
        curve.append({'epoch': epoch, 'train_loss': total / len(TRAIN), 'val_macro_AUC': val_auc})
        if val_auc > best_auc + 1e-5:
            best_auc, best_epoch, wait = val_auc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if patience and wait >= patience:
            break
    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    scores = predict_all(model)
    return {'params': n_params(model), 'epochs_run': len(curve), 'best_epoch': best_epoch, 'val_macro_AUC': best_auc,
            'train_seconds': seconds}, scores, curve


def test_report(scores):
    """Test macro AUC, F1, precision and recall. The thresholds come from VALIDATION only."""
    thresholds = validation_thresholds(Y[VAL], scores[VAL])            # thresholds from validation only
    out = diagnosis_metrics(Y[TEST], scores[TEST], thresholds)
    return {'test_macro_AUC': out['AUC'], 'test_macro_F1': out['F1'], 'test_macro_precision': out['Precision'], 'test_macro_recall': out['Recall']}


def calibration(scores):
    """Brier score and expected calibration error (10 equal-width bins), averaged over the five findings, on TEST."""
    brier, ece = [], []
    for j in range(len(CLASS_NAMES)):
        p, y = np.clip(scores[TEST, j], 0, 1), Y[TEST, j]
        brier.append(float(np.mean((p - y) ** 2)))
        bins, e = np.minimum((p * 10).astype(int), 9), 0.0
        for b in range(10):
            m = bins == b
            if m.any():
                e += m.mean() * abs(p[m].mean() - y[m].mean())
        ece.append(float(e))
    return {'test_brier': float(np.mean(brier)), 'test_ECE': float(np.mean(ece))}


# ---- 4.1 hyper-parameter sweep (validation only) ----------------------------------------------------------------
LRS = [1e-4, 2e-4, 1e-3, 3e-3]
FAMILIES = {
    'Linear probe': [(None, lambda h: LinearProbe)],
    'MLP probe': [(h, (lambda h: (lambda: MLPProbe(h)))(h)) for h in (32, 128, 512)],
    'Zero-shot + linear residual': [(None, lambda h: ZeroShotPlusLinear)],
    'Residual adapter (ours)': [(h, (lambda h: (lambda: AdapterH(h)))(h)) for h in (32, 128, 512)],
}
sweep_rows, run_store = [], {}
for family, options in FAMILIES.items():
    for hidden, factory in options:
        make = factory(hidden) if hidden is None else factory
        for lr in LRS:
            shift_w = .01 if family.startswith('Residual adapter') else 0.0
            info, scores, curve = train_run(make, lr, epochs=30, patience=8, seed=42, shift_w=shift_w)
            row = {'model': family, 'hidden': hidden if hidden is not None else '', 'lr': lr, **info}
            sweep_rows.append(row)
            run_store[(family, hidden, lr)] = (make, shift_w, info, scores, curve)
sweep = pd.DataFrame(sweep_rows)
sweep.to_csv(EX_DIR / 'extra_hyperparameter_sweep.csv', index=False)   # validation numbers only
print('Sweep runs:', len(sweep))

# ---- 4.2 pick the best setting per model on validation, then report test once ------------------------------------
selected = {}
for family in FAMILIES:
    sub = sweep[sweep['model'] == family]
    best = sub.loc[sub['val_macro_AUC'].idxmax()]
    hidden = None if best['hidden'] == '' else int(best['hidden'])
    selected[family] = (hidden, float(best['lr']))
comparison, curves, per_class = [], [], []
zs = {'model': 'Zero-shot baseline (frozen, no training)', 'selected_setting': 'vs normal + CLAHE', 'params': 0, 'epochs_run': 0,
      'best_epoch': 0, 'val_macro_AUC': macro_auc(Y[VAL], BASELINE[VAL]), 'train_seconds': 0.0}
zs.update(test_report(BASELINE)); zs.update(calibration(BASELINE))
comparison.append(zs)
SEL_SCORES = {'Zero-shot baseline (frozen, no training)': BASELINE}
for family, (hidden, lr) in selected.items():
    make, shift_w, info, scores, curve = run_store[(family, hidden, lr)]
    row = {'model': family, 'selected_setting': f"hidden={hidden}, lr={lr}" if hidden else f"lr={lr}", **info, **test_report(scores), **calibration(scores)}
    comparison.append(row)
    SEL_SCORES[family] = scores
    curves += [{'model': family, **c} for c in curve]
    for j, c in enumerate(CLASS_NAMES):
        per_class.append({'model': family, 'finding': c, 'test_AUC': float(roc_auc_score(Y[TEST, j], scores[TEST, j]))})
for j, c in enumerate(CLASS_NAMES):
    per_class.append({'model': zs['model'], 'finding': c, 'test_AUC': float(roc_auc_score(Y[TEST, j], BASELINE[TEST, j]))})
pd.DataFrame(comparison).to_csv(EX_DIR / 'extra_algorithm_comparison.csv', index=False)
pd.DataFrame(curves).to_csv(EX_DIR / 'extra_training_curves.csv', index=False)
pd.DataFrame(per_class).to_csv(EX_DIR / 'extra_per_class_auc.csv', index=False)
print(pd.DataFrame(comparison)[['model', 'selected_setting', 'params', 'val_macro_AUC', 'test_macro_AUC', 'test_macro_F1', 'train_seconds']].round(4).to_string())

# ---- 4.3 longer training for the selected adapter (does it converge?) -------------------------------------------
hid_a, lr_a = selected['Residual adapter (ours)']
long_rows = []
for epochs, patience in ((30, 0), (100, 10), (200, 20)):
    info, scores, curve = train_run(lambda: AdapterH(hid_a or 128), lr_a, epochs=epochs, patience=patience, seed=42, shift_w=.01)
    long_rows.append({'max_epochs': epochs, 'patience': patience, **info, **test_report(scores)})
    if epochs == 200:
        pd.DataFrame(curve).to_csv(EX_DIR / 'extra_long_training_curve.csv', index=False)
pd.DataFrame(long_rows).to_csv(EX_DIR / 'extra_long_training.csv', index=False)
print(pd.DataFrame(long_rows).round(4).to_string())

# ---- 4.4 seed stability (5 seeds) ------------------------------------------------------------------------------
seed_rows = []
SEED_MODELS = {name: (run_store[(name, h, l)][0], run_store[(name, h, l)][1], l) for name, (h, l) in selected.items()}
SEED_MODELS['Residual adapter (reported setting: hidden=128, lr=2e-4)'] = (lambda: AdapterH(128), .01, 2e-4)
for name, (make, shift_w, lr) in SEED_MODELS.items():
    for seed in (0, 1, 2, 3, 4):
        info, scores, _ = train_run(make, lr, epochs=30, patience=8, seed=seed, shift_w=shift_w)
        seed_rows.append({'model': name, 'seed': seed, 'val_macro_AUC': info['val_macro_AUC'], **test_report(scores)})
seeds = pd.DataFrame(seed_rows)
seeds.to_csv(EX_DIR / 'extra_seed_stability.csv', index=False)
print(seeds.groupby('model')[['val_macro_AUC', 'test_macro_AUC', 'test_macro_F1']].agg(['mean', 'std']).round(4).to_string())

# ---- 4.5 adapter ablation (hidden 128, lr 2e-4, 30 epochs, seed 42) ---------------------------------------------
abl_rows = []
for label, dropout, shift_w in (('reference (dropout 0.1, shift penalty 0.01)', .1, .01), ('no shift penalty', .1, 0.0),
                                ('strong shift penalty 0.1', .1, .1), ('no dropout', 0.0, .01)):
    info, scores, _ = train_run(lambda: AdapterH(128, dropout), 2e-4, epochs=30, patience=8, seed=42, shift_w=shift_w)
    abl_rows.append({'variant': label, **info, **test_report(scores)})
pd.DataFrame(abl_rows).to_csv(EX_DIR / 'extra_adapter_ablation.csv', index=False)
print(pd.DataFrame(abl_rows)[['variant', 'val_macro_AUC', 'test_macro_AUC', 'test_macro_F1']].round(4).to_string())

# ---- 4.6 paired patient-level bootstrap of the AUC gap between models -------------------------------------------
N_BOOT_GAP = int(globals().get('BOOTSTRAP_REPS', 2000))   # same number of patient resamples as Part 3.1
rng = np.random.default_rng(0)
patients = split_df.iloc[TEST]['patient'].to_numpy()
by_patient = {p: np.flatnonzero(patients == p) for p in np.unique(patients)}
names = list(by_patient)
def boot_macro(scores, idx):
    """Macro AUC on the test images in idx (used for the bootstrap)."""
    vals = [roc_auc_score(Y[TEST][idx, j], scores[TEST][idx, j]) for j in range(len(CLASS_NAMES)) if np.unique(Y[TEST][idx, j]).size == 2]
    return float(np.mean(vals))
ours = SEL_SCORES['Residual adapter (ours)']
pairs = {'adapter minus linear probe': SEL_SCORES['Linear probe'], 'adapter minus MLP probe': SEL_SCORES['MLP probe'],
         'adapter minus zero-shot + linear residual': SEL_SCORES['Zero-shot + linear residual'],
         'adapter minus zero-shot baseline': BASELINE}
deltas = {k: [] for k in pairs}
for _ in range(N_BOOT_GAP):
    pick = rng.choice(len(names), len(names), replace=True)
    idx = np.concatenate([by_patient[names[i]] for i in pick])
    a = boot_macro(ours, idx)
    for k, other in pairs.items():
        deltas[k].append(a - boot_macro(other, idx))
boot_out = {k: {'mean_gap': float(np.mean(v)), 'low_95': float(np.percentile(v, 2.5)), 'high_95': float(np.percentile(v, 97.5))} for k, v in deltas.items()}
write_json(boot_out, EX_DIR / 'extra_paired_bootstrap.json')
print(json.dumps(boot_out, indent=1))
print('PART 4 EXTRA EXPERIMENTS COMPLETE')
