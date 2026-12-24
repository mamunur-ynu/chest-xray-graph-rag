"""Turn X-ray image files into the two feature vectors. Needs a GPU, internet for the weights, and: pip install --no-deps medclip==0.0.3 wget; pip install transformers.
The image steps and models are the ones used on Kaggle for every feature file of this project."""
import glob
import os
import sys
import tempfile
import zipfile
import numpy as np
import torch
from PIL import Image

MED_MEAN, MED_STD = 0.5862785803043838, 0.27950088968644304
RAD_MEAN, RAD_STD, RAD_SIZE = 0.5307, 0.2583, 518


def med_prep(img):
    """CLAHE contrast step, black border to a square, 224 x 224."""
    import cv2
    img = Image.fromarray(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.array(img.convert("L"))))
    side = max(img.size)
    sq = Image.new("L", (side, side), 0)
    sq.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    a = np.asarray(sq.resize((224, 224), Image.BICUBIC).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy((a - MED_MEAN) / MED_STD).permute(2, 0, 1).contiguous().float()


def rad_prep(img):
    """Shorter side to 518 pixels, then the centre square."""
    img = img.convert("L")
    k = RAD_SIZE / min(img.size)
    img = img.resize((max(RAD_SIZE, round(img.width * k)), max(RAD_SIZE, round(img.height * k))), Image.BICUBIC)
    l, t = (img.width - RAD_SIZE) // 2, (img.height - RAD_SIZE) // 2
    a = np.asarray(img.crop((l, t, l + RAD_SIZE, t + RAD_SIZE)), dtype=np.float32) / 255
    return torch.from_numpy((a - RAD_MEAN) / RAD_STD)[None].expand(3, -1, -1).contiguous()


def load_medclip(folder, device):
    import requests
    import transformers
    import transformers.image_utils as iu
    # medclip 0.0.3 expects two names that newer transformers versions no longer have
    for _ in range(3):
        mod = sys.modules["transformers"]
        if not hasattr(mod, "CLIPFeatureExtractor"):
            setattr(mod, "CLIPFeatureExtractor", transformers.CLIPImageProcessor)
    if not hasattr(iu, "is_torch_tensor"):
        iu.is_torch_tensor = lambda x: isinstance(x, torch.Tensor)
    from medclip import MedCLIPModel, MedCLIPVisionModel, constants
    files = glob.glob(os.path.join(folder, "**", constants.WEIGHTS_NAME), recursive=True)
    if not files:
        os.makedirs(folder, exist_ok=True)
        url = requests.get(constants.PRETRAINED_URL_MEDCLIP_RESNET, timeout=60).text.strip()
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = os.path.join(tmp, "w.zip")
            with requests.get(url, stream=True, timeout=120) as r, open(path, "wb") as f:
                r.raise_for_status()
                for part in r.iter_content(1 << 20):
                    f.write(part)
            with zipfile.ZipFile(path) as z:
                root = os.path.realpath(folder)
                assert all(os.path.realpath(os.path.join(folder, n)).startswith(root) for n in z.namelist()), "unsafe path in archive"
                z.extractall(folder)
        files = glob.glob(os.path.join(folder, "**", constants.WEIGHTS_NAME), recursive=True)
    model = MedCLIPModel(vision_cls=MedCLIPVisionModel)
    missing, _ = model.load_state_dict(torch.load(files[0], map_location="cpu", weights_only=True), strict=False)
    assert not [k for k in missing if "position_ids" not in k], "weights do not match the model"
    return model.to(device).eval().requires_grad_(False)


class Encoder:
    def __init__(self, weights="medclip_weights", device="cuda"):
        from transformers import AutoModel
        self.device = device
        self.med = load_medclip(weights, device)
        self.rad = AutoModel.from_pretrained("microsoft/rad-dino").to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, path):
        """One image file -> MedCLIP vector (512), RAD-DINO mean-patch vector (768), RAD-DINO grid (12 x 12 x 768)."""
        img = Image.open(path)
        m = self.med.encode_image(med_prep(img)[None].to(self.device)).float().cpu().numpy()
        r = self.rad(pixel_values=rad_prep(img)[None].to(self.device)).last_hidden_state[:, 1:].float()
        grid = torch.nn.functional.adaptive_avg_pool2d(r.transpose(1, 2).reshape(1, 768, 37, 37), 12)[0].permute(1, 2, 0).cpu().numpy()
        return m, r.mean(1).cpu().numpy(), grid
