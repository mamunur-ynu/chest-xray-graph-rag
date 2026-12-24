"""The two systems we compare with: untrained (zero-shot) MedCLIP and the adapter of the first version of this project."""
import numpy as np
import torch
from .models import unit


class Baselines:
    def __init__(self, handover, features, adapter_file):
        self.T = unit(np.load(f"{handover}/class_text_embeddings.npy"))
        self.normal = np.load(f"{handover}/normal_text_embedding.npy").ravel()
        self.scale = float(np.load(f"{features}/features_medclip.npz", allow_pickle=True)["med_logit_scale"])
        w = torch.load(adapter_file, map_location="cpu", weights_only=True)["state_dict"]
        self.w = {k.split("delta.")[1]: v.numpy() for k, v in w.items() if k.startswith("delta.")}

    def zero_shot(self, med):
        """Similarity to the sentence of the finding minus similarity to the 'normal' sentence."""
        x = unit(med)
        return self.scale * (x @ self.T.T - (x @ self.normal)[:, None])

    def adapter(self, med):
        x = unit(med)
        h = np.maximum(x @ self.w["0.weight"].T + self.w["0.bias"], 0)
        shifted = unit(x + h @ self.w["3.weight"].T + self.w["3.bias"])
        return self.zero_shot(med) + 10 * (shifted - x) @ self.T.T
