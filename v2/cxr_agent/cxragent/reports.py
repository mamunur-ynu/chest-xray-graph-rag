"""Read a radiology report with fixed word rules: which of 12 diseases does it affirm, and in which sentence?"""
import re
import numpy as np
from . import TWELVE

RULES = {
    "Atelectasis": r"atelecta",
    "Cardiomegaly": r"cardiomegaly|enlarged (?:cardiac|heart)|(?:cardiac silhouette|heart)(?: size)? (?:is |remains |appears )?(?:\w+ )?enlarged|cardiac enlargement|enlargement of the (?:cardiac|heart)",
    "Consolidation": r"consolidat",
    "Edema": r"edema|vascular congestion|pulmonary congestion|fluid overload|heart failure",
    "Pleural Effusion": r"(?<!pericardial )effusion|pleural fluid",
    "Enlarged Cardiomediastinum": r"widen\w+[^.]{0,25}mediastin|mediastin\w+[^.]{0,20}(?:widen|enlarg|prominen)|enlarged cardiomediastin|cardiomediastinal silhouette (?:is |remains )?(?:\w+ )?enlarged",
    "Lung Lesion": r"nodul|\bmass(?:es)?\b|lesion|tumor|cavit",
    "Lung Opacity": r"opaci|infiltrat|airspace disease|air.space disease|reticular|interstitial (?:marking|prominence)",
    "Pneumonia": r"pneumonia|infection|infectious|aspiration",
    "Pneumothorax": r"pneumothora",
    "Pleural Other": r"pleural thickening|fibrothorax|pleural (?:scar|plaque)",
    "Fracture": r"fractur",
}
NEG_BEFORE = re.compile(r"\b(?:no|without|negative for|free of|clear of|resolved|resolution of|not|rule out|exclude|absence of|nor)\b[^.;]{0,80}$")
NEG_AFTER = re.compile(r"^[^.;]{0,30}\b(?:has resolved|have resolved|is not seen|not identified|not visualized|is excluded)\b")
NEG_INSIDE = re.compile(r"\b(?:not|no|never|without)\b")          # "the heart is not enlarged"
DOUBT = re.compile(r"\b(?:possib\w+|may|might|could|versus|vs|question\w*|suspicious|cannot be excluded|not excluded|cannot exclude|potential\w*|suggest\w*|concern\w*|differential|either|probabl\w+|likely)\b")
# Diseases for which a sentence with a doubt word is skipped (chosen on 324 labelled training images).
SKIP_DOUBT = {"Cardiomegaly", "Consolidation", "Pleural Effusion", "Pneumonia", "Pneumothorax", "Pleural Other"}
# Stricter Edema rule (version 1.3): only the word "edema", without "vascular congestion" or "heart failure".
# On the Indiana reports it raises precision from 0.42 to 0.56 and keeps recall 1.00. The tested model was taught with the
# rule in RULES, so that one stays the default. Swapping them changes the macro AUC by less than 0.0002.
EDEMA_STRICT = re.compile(r"edema")
_COMPILED = {d: re.compile(p) for d, p in RULES.items()}


def sentences(text):
    """Split a report into lower-case sentences."""
    text = re.sub(r"\s+", " ", str(text).lower())
    parts = re.split(r"(?<=[a-z\)])\.\s+|\n|(?<=[a-z])\s+\d\.\s*|;\s*", text)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def affirming_sentence(sents, disease, strict_edema=False):
    """First sentence that states the disease is present, or None."""
    pattern = EDEMA_STRICT if strict_edema and disease == "Edema" else _COMPILED[disease]
    for s in sents:
        if disease in SKIP_DOUBT and DOUBT.search(s):
            continue
        for m in pattern.finditer(s):
            if not NEG_INSIDE.search(m.group()) and not NEG_BEFORE.search(s[:m.start()]) and not NEG_AFTER.search(s[m.end():]):
                return s
    return None


def read_report(findings, impression="", strict_edema=False):
    """0/1 vector over the 12 diseases."""
    sents = sentences(f"{findings} . {impression}")
    return np.array([affirming_sentence(sents, d, strict_edema) is not None for d in TWELVE], dtype=np.int8)
