"""Read every X-ray once, make it 256 x 256 grey, keep it as numbers on the scratch disk. No image is shown or saved as output."""
import os, re, sys, time, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
S = 256; OUT = "/tmp/u11"; os.makedirs(OUT, exist_ok=True)
C14 = ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Lesion", "Lung Opacity", "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"]
N14 = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"]
def read(p):
    try:
        im = Image.open(p); im.draft("L", (S * 2, S * 2)); return np.asarray(im.convert("L").resize((S, S), Image.BILINEAR), np.uint8)
    except Exception: return None
def main(NIH, CHEX, IU, val_paths_csv):
    T = time.time(); where = {}
    for d, _, fs in os.walk(NIH):
        for f in fs:
            if f.endswith(".png") and not f.startswith("."): where.setdefault(f, os.path.join(d, f))
    def one(n):
        for d, sub, fs in os.walk(NIH):
            if n in fs: return os.path.join(d, n)
            sub[:] = [s for s in sub if s != "images"]
    m = pd.read_csv(one("Data_Entry_2017.csv")).set_index("Image Index"); te = set(open(one("test_list.txt")).read().split()); tr = open(one("train_val_list.txt")).read().split()
    a = m.loc[sorted(n for n in tr if n in where)].reset_index(); b = m.loc[sorted(n for n in te if n in where)].reset_index()
    a = a[~a["Patient ID"].isin(set(b["Patient ID"]))]
    u = np.unique(a["Patient ID"]); hv = set(np.random.default_rng(1).choice(u, int(.1 * len(u)), replace=False).tolist())      # the SAME 10% validation patients as in U8
    n = pd.concat([a, b]); y = np.stack([n["Finding Labels"].str.split("|").map(lambda v: k in v) for k in N14], 1).astype(np.int8)
    N = pd.DataFrame(dict(key=n["Image Index"].values, path=[where[k] for k in n["Image Index"]], patient=n["Patient ID"].astype(str).values, view=n["View Position"].values, src=0,
                          split=["test" if k in te else "val" if p in hv else "train" for k, p in zip(n["Image Index"], n["Patient ID"])]))
    ys = np.zeros((len(N), 28), np.int8); ys[:, :14] = y
    root = CHEX if os.path.exists(f"{CHEX}/train.csv") else os.path.join(CHEX, "CheXpert-v1.0-small")
    f = pd.concat([pd.read_csv(f"{root}/train.csv"), pd.read_csv(f"{root}/valid.csv")]); f = f[f["Frontal/Lateral"] == "Frontal"].reset_index(drop=True); pt = f["Path"].str.extract(r"(patient\d+)")[0]
    vp = set(open(val_paths_csv).read().split()); assert len(vp) == 300 and len(vp & set(pt)) == 300
    z = np.stack([np.where(f[k].fillna(0) == -1, 1 if k in ("Atelectasis", "Edema") else 0, f[k].fillna(0)) for k in C14], 1).astype(np.int8)
    C = pd.DataFrame(dict(key=f["Path"], path=[os.path.join(root, p.split("/", 1)[1]) for p in f["Path"]], patient=pt, view=f["AP/PA"].fillna(""), src=1,
                          split=["test" if "/valid/" in p else "val" if q in vp else "train" for p, q in zip(f["Path"], pt)]))
    yc = np.zeros((len(C), 28), np.int8); yc[:, 14:] = z
    pr = pd.read_csv(IU + "/indiana_projections.csv"); pr = pr[pr["projection"] == "Frontal"].reset_index(drop=True); wi = {f_: os.path.join(d, f_) for d, _, fs in os.walk(IU) for f_ in fs if f_.endswith(".png")}
    I = pd.DataFrame(dict(key=pr["filename"], path=[wi.get(k, "") for k in pr["filename"]], patient=pr["uid"].astype(str), view="", src=2, split="test"))
    R = pd.concat([N, C, I], ignore_index=True); Y = np.concatenate([ys, yc, np.zeros((len(I), 28), np.int8)])
    for s in (0, 1): g = R[R.src == s]; assert not set(g[g.split == "train"].patient) & set(g[g.split != "train"].patient), "patient overlap"
    print(R.groupby(["src", "split"]).agg(images=("key", "size"), patients=("patient", "nunique")), flush=True)
    X = np.lib.format.open_memmap(f"{OUT}/x.npy", "w+", np.uint8, (len(R), S, S)); ok = np.zeros(len(R), bool)
    with Pool(os.cpu_count()) as pool:
        for i, v in enumerate(pool.imap(read, R.path.tolist(), chunksize=64)):
            if v is not None: X[i] = v; ok[i] = True
            if i % 30000 == 0: print("read", i, round(time.time() - T), flush=True)
    X.flush(); R["ok"] = ok; R.drop(columns="path").to_csv(f"{OUT}/rows.csv", index=False); np.save(f"{OUT}/y.npy", Y); print("unreadable", int((~ok).sum()), "seconds", round(time.time() - T), flush=True)
if __name__ == "__main__": main(*sys.argv[1:5])
