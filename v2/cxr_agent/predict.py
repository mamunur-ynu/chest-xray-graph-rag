"""Answer for one X-ray:  python predict.py image.jpg --model model.npz [--reports reports.csv]
Needs a GPU and the encoder weights (see cxragent/encode.py). Research only, not for patients."""
import argparse
import json
import pandas as pd
from PIL import Image
from cxragent.agent import Agent, as_text
from cxragent.encode import Encoder
from cxragent.locate import Locator
from cxragent.system import TwoEncoderModel


def build_agent(model_file, reports_file=None, locator_file=None, site=""):
    """site: name of a hospital whose limits are stored in the model file, for example nih or chexpert."""
    model, extra = TwoEncoderModel.load(model_file)
    if site:
        extra = {k[len(site) + 1:]: v for k, v in extra.items() if k.startswith(site + "_")}
    reports = None
    if reports_file:      # private file; without it the agent answers but shows no sentences
        reports = pd.read_csv(reports_file).fillna("").set_index("study").loc[model.index.studies].reset_index()
    return Agent(model, extra["low"], extra["high"], (extra["cal_slope"], extra["cal_intercept"]), reports,
                 Locator.load(locator_file) if locator_file else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--model", default="model.npz")
    p.add_argument("--site", default="", help="limits of this hospital (two-hospital model: nih or chexpert)")
    p.add_argument("--locator", default="locator.npz")
    p.add_argument("--reports")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", action="store_true", help="print the full answer with its trace")
    a = p.parse_args()
    result = build_agent(a.model, a.reports, a.locator, a.site).run(*Encoder(device=a.device)(a.image), size=Image.open(a.image).size)
    print(json.dumps(result, indent=1) if a.json else as_text(result))
