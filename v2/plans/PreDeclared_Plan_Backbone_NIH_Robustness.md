# Pre-declared plan: second backbone, NIH check, robustness
Written 23 December 2026, before the features were extracted.

## Second backbone (BiomedCLIP, frozen)
- Same patients, splits, labels, linear probe, adapter, learning rates and early stopping as MedCLIP. Ten seeds.
- PRIMARY: test macro AUC of the linear probe, BiomedCLIP minus MedCLIP, patient bootstrap 95% interval. Also reported: zero-shot, adapter, and adapter minus probe on BiomedCLIP.
- MedCLIP was pre-trained with CheXpert images, BiomedCLIP was not, so the comparison is not neutral.

## NIH ChestX-ray14 sample (cross-dataset check, not clinical validation)
- All models are frozen before NIH is loaded. No NIH image is used for training or for any choice.
- Labels: Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion (= Pleural Effusion). Infiltration and Pneumonia are not merged.
- PRIMARY: macro AUC of the saved MedCLIP adapter minus zero-shot MedCLIP on NIH, patient bootstrap 95% interval.
- Also reported: AUC and number of positives for each finding, linear probe, BiomedCLIP. A finding with fewer than 30 positives is marked as uncertain.
- NIH labels come from text mining, so label noise and domain shift cannot be separated.

## Robustness (202 test images, descriptive)
- JPEG quality 30 and 10; resolution reduced to 112 and 56 pixels; contrast x0.5 and x1.5. Report the change in macro AUC for each.
- Subgroups: sex, age (under 65, 65 and over), AP and PA view, with counts.
