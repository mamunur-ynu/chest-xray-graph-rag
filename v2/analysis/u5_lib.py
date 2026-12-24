# U5 analysis helpers (see PreDeclared_Plan_U5_Explain_Scale.md)
import numpy as np, pandas as pd, torch
SIZE = 1024
F3 = ['Atelectasis', 'Cardiomegaly', 'Pleural Effusion']; N3 = {'Atelectasis': 'Atelectasis', 'Cardiomegaly': 'Cardiomegaly', 'Effusion': 'Pleural Effusion'}
def load_boxes(d, names):
    """One row per (image, finding); a mask on a 128 x 128 grid (8-pixel steps) holds all its boxes."""
    b = pd.read_csv(d + 'nih_boxes.csv'); b = b[b['Finding Label'].isin(N3)]; ix = {n: i for i, n in enumerate(names)}; rows, masks = [], []
    c = np.arange(4, SIZE, 8)
    for (im, f), g in b.groupby(['Image Index', 'Finding Label']):
        if im not in ix: continue
        m = np.zeros((128, 128), bool)
        for _, r in g.iterrows():
            x, y, w, h = [float(v) for v in r.iloc[2:6]]; m |= ((c[:, None] >= y) & (c[:, None] <= y + h) & (c[None] >= x) & (c[None] <= x + w))
        rows.append((im, ix[im], N3[f])); masks.append(m)
    return pd.DataFrame(rows, columns=['image', 'i', 'finding']), np.array(masks)
def up128(m):
    """n x g x g maps -> n x 128 x 128, smooth."""
    return torch.nn.functional.interpolate(torch.tensor(np.asarray(m, np.float32))[:, None], size=(128, 128), mode='bilinear', align_corners=False)[:, 0].numpy()
def hits(M, masks): k = M.reshape(len(M), -1).argmax(1); return masks.reshape(len(M), -1)[np.arange(len(M)), k].astype(float)
def energy(M, masks):
    """Share of the positive part of the map (above its own median) that lies in the box, divided by the box's share of the image."""
    p = np.maximum(M - np.median(M.reshape(len(M), -1), 1)[:, None, None], 0); return (p * masks).sum((1, 2)) / np.maximum(p.sum((1, 2)), 1e-9) / masks.mean((1, 2))
