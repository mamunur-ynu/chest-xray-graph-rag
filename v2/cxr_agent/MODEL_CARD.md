# Model card: cxragent 1.2
24 December 2026. Student research project. **Not a medical device. Not for patients.**

## Model
Average of three linear heads on frozen encoders: MedCLIP + CheXpert labels, MedCLIP + report text, RAD-DINO + CheXpert labels. Findings: Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion.

## Training data
190,050 frontal CheXpert images with labels (64,234 patients) and 18,478 images with a report. Validation: 977 images. No patient is in two sets.

## Results (95% patient-bootstrap intervals)
| Macro AUC | CheXpert test, 202 images | NIH test list, 25,596 images |
|---|---|---|
| Zero-shot MedCLIP | 0.743 (0.711 to 0.774) | 0.678 (0.669 to 0.686) |
| First version (adapter) | 0.856 (0.831 to 0.880) | 0.787 (0.779 to 0.795) |
| **Final model** | **0.887 (0.865 to 0.906)** | **0.811 (0.803 to 0.818)** |

Answer or refer (limits set on validation for 95% sensitivity and specificity):
| | CheXpert test | NIH |
|---|---|---|
| Decisions answered | 53.9% | 60.4% |
| Wrong among the answered | 7.0% | 9.8% |
| Sensitivity kept | 0.923 | 0.877 |
| Specificity kept | 0.982 | 0.944 |

## Version 1.1: two-hospital model (model_two_hospitals.npz)
Adds two label heads trained on NIH training images (weight 0.4) and limits set for one hospital at a time.
| NIH test list | Final model, CheXpert limits | Two-hospital model, NIH limits |
|---|---|---|
| Macro AUC | 0.811 | 0.823 |
| Wrong among the answers | 9.8% | 2.4% |
| Findings called absent | 12.3% | 2.5% |
| Decisions answered | 60.4% | 30.4% |

On the CheXpert test its AUC is 0.886. NIH is not an outside test for this version.
**Outside test (Indiana University, 3,818 frontal images, never used for training or limits): macro AUC 0.935 (0.923 to 0.946)**, old adapter 0.921, difference +0.014 (0.009 to 0.019). Few of these images show a finding (4.5% of the questions), so the number is not comparable with NIH.

A new hospital needs local labelled images: 100 to 1,000 with `limits_from_prior`, about 3,000 or more with `limits_for_site` (`cxragent/calibrate.py`). Without local labels, up to 20% of the answers were wrong (NIH).

**Set the limits for AP and PA images apart** (`limits_by_group`, new in 1.4). One limit for all images keeps the promise of 5% only on average: with limits from 3,000 images of the NIH test list, 11% of the positives on PA images were called absent. With one limit per view and 6,000 images it was 4.8% (AP) and 3.9% (PA), and 33.8% of the questions were answered. Mean of 20 random halves of the patients. This was found on the NIH test list itself, so it still needs a test elsewhere. The limits stored in the model file are the older ones, one per finding.

Location (`locator.npz`): shown only when the map is sure. Such a point lay in the radiologist's box in 69% of Atelectasis and 80% of Pleural Effusion images (tested where the finding is present). No location for Consolidation and Edema (no boxes to learn from).

## Known weaknesses of the final model with its CheXpert limits
- The 95% sensitivity target is missed on new data, clearly on NIH (0.877). About 1 in 8 positive findings there is called absent.
- At the balanced threshold it finds only 52% of Cardiomegaly on the CheXpert test.
- Probabilities do not transfer: too low on CheXpert test by 0.076, too high on NIH by 0.087. They must be recalibrated at each hospital.
- A later step (whole EVA-X network, `../results_notes/Results_U11_Limits_per_View.md`) reaches 0.806 on AP views; it is not in this package.
- Weaker on AP views (0.773) than PA views (0.829), and in patients of 65 and older (0.793). Version 1.1: 0.786, 0.839, 0.804.
- The old heat maps showed the right place only for the heart. They are replaced by the locator above, which shows a place only when it is sure.
- The knowledge graph and extra agent signals did not help and are not in the model.

## Data overlap to declare
- RAD-DINO was pre-trained, without labels, on CheXpert and NIH images, very likely including both test sets. MedCLIP saw CheXpert.
- The CheXpert test images were used in earlier analyses of this project.
- NIH labels were made from reports by software and contain errors.

## Speed
Encoding took 0.22 seconds per image on a Kaggle T4 GPU; the rest takes about a millisecond.
