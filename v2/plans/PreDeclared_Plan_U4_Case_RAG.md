# Pre-declared plan U4: case-based RAG over real radiology reports
Written 24 December 2026, after work on training and validation data only, before any U4 result on the test images or on NIH.

## Why
The old system never read the 18,771 reports it had. Its graph evidence pointed the wrong way (see the retrieval audit). U4 replaces that evidence: find similar chest X-rays of OTHER patients and read what radiologists wrote about them.

## System (all choices fixed here)
- Database: 18,478 studies with a report and an image feature, 13,704 patients. No validation or test patient is in it.
- Reading the reports: fixed word rules for 12 diseases with a negation rule. Checked automatically on 324 training images that have both a report and CheXpert labels. For each disease, sentences with doubt words ("possible", "may") are skipped if that agreed better with those 324 labels (Cardiomegaly, Consolidation, Pleural Effusion, Pneumonia, Pneumothorax, Pleural Other).
- Model A, label probe: linear, 3,320 images with CheXpert labels, L2 0.01.
- Model B, report probe: linear, 18,478 images, trained on what the reports say, no CheXpert label in training, L2 0.01.
- Case retrieval: the 100 nearest database images in the space of model B's 12 scores (each score divided by its spread, cosine). Evidence for a disease = share of these reports that affirm it.

## Validation results known before the test
A 0.810, B 0.815, A and B averaged 0.817, case evidence alone 0.804 (macro AUC). 12-disease ranking MAP: fixed list 0.658, case retrieval 0.758, B 0.773, learned ranker 0.772. Adding case evidence to A and B gave no AUC gain, so none is claimed. Agreement between A and the cases was a worse error signal than A's own margin, so no such agent claim is made.

## Tests
1. PRIMARY: 12-disease ranking on test, MAP, case retrieval minus the old graph + agent system, same queries, patient bootstrap 95% interval.
2. Case retrieval minus the fixed prevalence list, and minus 100 RANDOM reports (control). MRR is always shown beside MAP.
3. B minus A, macro AUC of the five findings. We call them "about equal" only if the lower end of the interval is above -0.03.
4. (A+B)/2 minus A, macro AUC.
5. Tests 3 and 4 again on NIH (5,606 images, patient bootstrap).
Every result is reported, also a null result or a loss.

## Limits known now
- The test images were used in earlier analyses, so this is not an untouched test set. MAP was preferred after an earlier test showed that MRR favours a fixed list.
- The word rules are noisy: precision against CheXpert labels is low for Pneumonia, Consolidation and Pleural Other.
- MedCLIP saw CheXpert images in its own pre-training.
