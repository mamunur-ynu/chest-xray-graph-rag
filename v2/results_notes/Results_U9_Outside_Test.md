# Results U9: a hospital the models never saw, fewer local labels, surer locations
24 December 2026. Plan first (PreDeclared_Plan_U9_Outside_Test.md); parts C2 and F were added later and are marked there. The report is not changed.

## A. Outside test: Indiana University (Open-I)
3,818 frontal X-rays of 3,689 patients. Labels: MeSH codes given by hand to each report. Not used before in this project and not in the pre-training list of RAD-DINO. Run once.
| Model | Macro AUC, five findings |
|---|---|
| Zero-shot MedCLIP | 0.764 (0.744 to 0.782) |
| Old adapter (first version of the project) | 0.921 (0.909 to 0.932) |
| U7 model | 0.932 (0.920 to 0.943) |
| **Two-hospital model** | **0.935 (0.923 to 0.946)** |
- PRIMARY: two-hospital model minus old adapter **+0.014 (0.009 to 0.019)**.
- Per finding, two-hospital: Atelectasis 0.855, Cardiomegaly 0.941, Consolidation 0.972 (28 positives), Edema 0.949 (45 positives), Pleural Effusion 0.960.
- For Pleural Effusion the old adapter is equally good (0.960).
- The AUC is higher than at NIH. Only 4.5% of the Indiana questions have the answer "present" and many patients are healthy, which makes the task easier. It does not mean that the model is better than at NIH.

Case retrieval, U7 index, 1,174 Indiana images with a finding: mean average precision 0.653, fixed list 0.519, difference **+0.134 (0.120 to 0.148)**. The relevant findings are read from the Indiana reports by our word rules.

Limits used unchanged at Indiana:
| System | Answered | Wrong among answers | Findings kept |
|---|---|---|---|
| U7 model, old limits | 84.7% | 1.7% | 84.9% |
| Two-hospital, CheXpert limits | 81.5% | 1.8% | 88.8% |
| Two-hospital, NIH limits | 57.1% | 0.3% | 97.3% |

Read "wrong" with care: saying "absent" to everything would be wrong in only 4.5% of the questions here. "Findings kept" (not called absent) matters more.

## B. Fewer local labels
New rule: start from the calibration of another hospital, correct it with the local labels (`limits_from_prior`). Mean of 20 draws.
| Local images | Hospital | Earlier rule: answered / wrong | New rule: answered / wrong | Findings kept, new |
|---|---|---|---|---|
| 100 | Indiana | 1.7% / 22.9% | **34.5% / 0.9%** | 98.7% |
| 300 | Indiana | 19.4% / 2.9% | **38.5% / 1.1%** | 98.4% |
| 1,000 | Indiana | 33.5% / 1.8% | 44.8% / 1.0% | 98.4% |
| 100 | NIH | 1.4% / 36.7% | 25.2% / 7.1% | 98.1% |
| 300 | NIH | 8.5% / 9.3% | **22.5% / 4.4%** | 98.4% |
| 1,000 | NIH | 15.2% / 5.4% | 21.8% / 3.8% | 98.5% |
| 3,000 | NIH | **26.0% / 2.7%** | 20.7% / 3.3% | 98.6% |
- NIH rows: U7 model, for which NIH is an outside hospital. Indiana rows: two-hospital model.
- With 3,000 images the earlier rule is the better one. Without any local label the new rule was wrong in 19.9% of its NIH answers, so at least 100 to 300 labels are needed.

## C. AP views: not solved
- Heads for AP images only: no gain on validation (0.8288 to 0.8297), so not tested further.
- Small network on both encoders: NIH AP +0.003 (0.001 to 0.004), CheXpert +0.004 (-0.002 to 0.010). Real but too small for the extra complexity. Not used.
- The gap is not explained by sicker comparison patients: against healthy images only, AP is 0.811 and PA 0.882. The likely limit is the image and the frozen encoders.

## D. Word rules against hand codes (3,826 reports)
| Finding | Precision | Recall |
|---|---|---|
| Atelectasis | 0.83 | 0.97 |
| Cardiomegaly | 0.95 | 0.90 |
| Consolidation | 0.84 | 0.90 |
| Pleural Effusion | 0.95 | 0.85 |
| Edema | **0.42** | 1.00 |
- Edema: the rule says yes in 99 reports, the hand codes in 42. In 25 of the 99 the sentence is about congestion or heart failure (2 of them hand-coded as edema), in 74 it contains the word edema (40 hand-coded). The rule is too generous.
- This checks five findings. The supporting findings of the knowledge graph still need the hand check (U2).

## E. Full path
The package read all 3,818 image files on Kaggle, 0 failed, 0.25 s per image. `predict.py` answered for three files.
Bug found and fixed: for pictures that are not square, the location in the answer was given for the centre square, not for the whole picture.
After this run the location step was changed again (below); that change is covered by unit tests, not by a new GPU run.

## F. Heat maps
- Smoothing did not help: -0.009 (-0.022 to 0.000).
- The map knows when it is unsure. Peak inside the box, sure half against unsure half: Atelectasis **69%** against 41%, Pleural Effusion **80%** against 49%.
- The agent now shows a place only for a sure map. It therefore stays silent for about half of these images.
