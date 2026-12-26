"""Fine-tune one EVA-X network on NIH + CheXpert training patients. Usage: train.py size seed epochs weights out [data folder]"""
import sys, time, math, copy, numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from eva_x import EVA_X, checkpoint_filter_fn
size, seed, epochs, weights, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]; D = sys.argv[6] if len(sys.argv) > 6 else "/tmp/u11"
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(seed); np.random.seed(seed); T0 = time.time(); IMG = 256
NI, CI = [0, 1, 2, 3, 4], [14 + i for i in (8, 2, 6, 5, 10)]       # the five findings in the NIH block and in the CheXpert block
R = pd.read_csv(f"{D}/rows.csv", dtype={"patient": str}); Y = torch.from_numpy(np.load(f"{D}/y.npy")).float(); X = np.load(f"{D}/x.npy", mmap_mode="r")
src = torch.from_numpy(R.src.to_numpy().copy()); tr = np.flatnonzero((R.split == "train") & R.ok); ev = np.flatnonzero((R.split != "train") & R.ok)
kw = dict(img_size=IMG, patch_size=16, mlp_ratio=4 * 2 / 3, swiglu_mlp=True, use_rot_pos_emb=True, ref_feat_shape=(14, 14), num_classes=28, drop_path_rate=.2)
kw.update(dict(S=dict(embed_dim=384, depth=12, num_heads=6), B=dict(embed_dim=768, depth=12, num_heads=12, qkv_fused=False, scale_mlp=True))[size])
net = EVA_X(**kw)
if weights != "none":
    sd = checkpoint_filter_fn(torch.load(weights, map_location="cpu", weights_only=True), net); msg = net.load_state_dict(sd, strict=False); print("missing", msg.missing_keys, "unexpected", msg.unexpected_keys, flush=True)
    assert not msg.unexpected_keys and all(k.startswith(("head", "fc_norm")) for k in msg.missing_keys), "weights do not fit"
torch.nn.init.trunc_normal_(net.head.weight, std=2e-5); torch.nn.init.zeros_(net.head.bias); net.to(dev); ema = copy.deepcopy(net).eval().requires_grad_(False)
BS, ACC, LR, LD = (128, 1, 1.25e-4, .55) if size == "S" else (64, 2, 1.25e-4, .65)      # peak 2.5e-4 for a batch of 256
if dev == "cpu": BS = 8
def layer(n): return 0 if n.startswith(("patch_embed", "cls_token", "pos_embed")) else int(n.split(".")[1]) + 1 if n.startswith("blocks.") else 13
G = {}
for n, p in net.named_parameters(): k = (layer(n), p.ndim > 1 and "token" not in n and "pos_embed" not in n); G.setdefault(k, []).append(p)
opt = torch.optim.AdamW([dict(params=v, lr=0., s=LD ** (13 - k[0]), weight_decay=.05 if k[1] else 0.) for k, v in G.items()], betas=(.9, .999)); sc = torch.amp.GradScaler(dev, enabled=dev == "cuda")
steps = len(tr) // BS; total = steps * epochs; warm = steps; M, S_ = .485, .229
def lr_at(i): return LR * (i / warm if i < warm else .5 * (1 + math.cos(math.pi * (i - warm) / max(total - warm, 1))))
def get(i): i = np.sort(i); return i, torch.from_numpy(np.stack([X[j] for j in i])).to(dev, non_blocking=True).float()[:, None] / 255
def augment(x):
    n = len(x); a = (torch.rand(n, device=dev) - .5) * 2 * math.radians(10); s = 1 / (1 + (torch.rand(n, device=dev) - .3) * .3); f = torch.where(torch.rand(n, device=dev) < .5, -1., 1.); t = (torch.rand(n, 2, device=dev) - .5) * .12
    th = torch.stack([torch.stack([s * a.cos() * f, -s * a.sin(), t[:, 0]], 1), torch.stack([s * a.sin() * f, s * a.cos(), t[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False); g = torch.exp((torch.rand(n, 1, 1, 1, device=dev) - .5) * .5); c = 1 + (torch.rand(n, 1, 1, 1, device=dev) - .5) * .4
    return (x.clamp(1e-4, 1) ** g - .5) * c + .5
norm = lambda x: ((x - M) / S_).expand(-1, 3, -1, -1)
@torch.no_grad()
def predict(m, idx, features=False):
    P, H = np.zeros((len(idx), 28), np.float32), np.zeros((len(idx), net.embed_dim), np.float16)
    for b in range(0, len(idx), 128):
        j, x = get(idx[b:b + 128]); x = norm(x)
        with torch.autocast(dev, torch.float16, enabled=dev == "cuda"): h = m.forward_head(m.forward_features(x), pre_logits=True); g = m.forward_head(m.forward_features(x.flip(3)), pre_logits=True); p = (m.head(h) + m.head(g)) / 2
        P[b:b + 128] = p.float().cpu().numpy(); H[b:b + 128] = ((h + g) / 2).float().cpu().numpy()
    return P, H
def auc(y, p): return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(5) if 0 < y[:, j].sum() < len(y)]))
vn, vc = np.flatnonzero((R.split == "val") & (R.src == 0) & R.ok), np.flatnonzero((R.split == "val") & (R.src == 1) & R.ok); it = 0
for ep in range(epochs):
    order = np.random.permutation(tr); net.train(); run = 0
    for b in range(steps):
        i, x = get(order[b * BS:(b + 1) * BS]); y = Y[i].to(dev); s = src[i].to(dev); mask = torch.zeros_like(y); mask[s == 0, :14] = 1; mask[s == 1, 14:] = 1
        with torch.autocast(dev, torch.float16, enabled=dev == "cuda"): z = net(norm(augment(x)))
        loss = (F.binary_cross_entropy_with_logits(z.float(), y, reduction="none") * mask).sum() / mask.sum(); sc.scale(loss / ACC).backward(); run += loss.item(); it += 1
        if it % ACC == 0:
            for g in opt.param_groups: g["lr"] = lr_at(it) * g["s"]
            sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); d = min(.9995, it / (it + 10))
            with torch.no_grad(): torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - d)
        if b % 500 == 0: print(f"{size}{seed} ep {ep} step {b}/{steps} loss {run / (b + 1):.4f} sec {time.time() - T0:.0f}", flush=True)
    a, _ = predict(ema, vn); c, _ = predict(ema, vc); v = R.view.to_numpy()[vn]; yn = Y.numpy()[vn][:, NI]; ap = v == "AP"
    print(f"VAL {size}{seed} epoch {ep + 1}: NIH {auc(yn, a[:, NI]):.4f} AP {auc(yn[ap], a[ap][:, NI]):.4f} PA {auc(yn[~ap], a[~ap][:, NI]):.4f} | CheXpert {auc(Y.numpy()[vc][:, CI], c[:, CI]):.4f} | {time.time() - T0:.0f}s", flush=True)
    torch.save({k: w.half() if w.is_floating_point() else w for k, w in ema.state_dict().items()}, f"{out}/evax_{size}{seed}.pt")
P, H = predict(ema, ev); np.savez_compressed(f"{out}/pred_{size}{seed}.npz", idx=ev, logits=P.astype(np.float16)); np.savez_compressed(f"{out}/feat_{size}{seed}.npz", idx=ev, feat=H); print("DONE", size, seed, round(time.time() - T0), flush=True)
