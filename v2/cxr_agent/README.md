# cxragent
A chest X-ray research system. It scores five findings, answers only when the score is clear, shows sentences from reports of similar patients, and writes down each step. **Research only. Not for patients.**

## What happens to one X-ray
1. **Encode** (`encode.py`): two frozen encoders, MedCLIP and RAD-DINO, turn the image into numbers.
2. **Classify** (`system.py`, `models.py`): small linear heads on each encoder, taught by CheXpert labels or by report text. The final score is the average of the three heads that validation chose.
3. **Answer or refer** (`agent.py`): "absent", "present", or "refer to a doctor". The two limits per finding come from validation patients.
4. **Retrieve** (`retrieve.py`, `reports.py`): the 100 most similar X-rays of other patients, and the sentences in their reports that state the finding.
5. **Locate** (`locate.py`): for a finding called present, the most likely place in the picture, only if the map is sure.
6. **Explain**: a trace of all steps. The similar cases do not change the answer.

## Use
```
pip install -e .
python -m pytest                                   # tests on made-up data, no private file needed
python train.py  --handover H --features F --u5 U --u7 V    # fits the heads, saves model.npz
python evaluate.py --handover H --features F --u5 U --adapter A  # all result tables, results/*.csv
python predict.py image.jpg --reports reports.csv  # one image, needs a GPU
python predict.py image.jpg --model model_two_hospitals.npz --site nih   # limits of one hospital
```
H, F, U and V are the private data folders, A is the old adapter file. They are not in this package: CheXpert images, CheXpert Plus reports and the features made from them have their own licences.

## Files
| File | Job |
|---|---|
| `cxragent/reports.py` | word rules that read a report |
| `cxragent/models.py` | linear heads |
| `cxragent/retrieve.py` | similar cases |
| `cxragent/agent.py` | answer-or-refer rule, trace |
| `cxragent/baseline.py` | zero-shot MedCLIP and the old adapter, for comparison |
| `cxragent/system.py` | puts the model together, save and load |
| `cxragent/metrics.py` | AUC, average precision, calibration, patient bootstrap |
| `cxragent/calibrate.py` | sets the limits for a new hospital, also apart for AP and PA images (`limits_by_group`) |
| `cxragent/locate.py` | where the finding is |
| `cxragent/encode.py` | image to features |
| `MODEL_CARD.md` | results, limits, data, what not to claim |
