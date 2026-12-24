# Results: second backbone, NIH check, robustness
Run 24 December 2026 (Kaggle notebook "CXR upgrade feature extraction", version 2). Plan: PreDeclared_Plan_Backbone_NIH_Robustness.md.

Checks: the new MedCLIP features equal the saved ones (cosine 1.000 for all 202 test images). The saved adapter gives 0.856 again.
Correction: the first analysis used BiomedCLIP text vectors inside the MedCLIP adapter by mistake. It showed as 0.661 on clean test images instead of 0.856. All adapter numbers for NIH, robustness and subgroups were computed again. Only the corrected numbers are here. The plan did not change.

## 1. NIH ChestX-ray14 sample: 5,606 images, 4,230 patients, no NIH image used for training
| Model | Macro AUC (95% interval) |
|---|---|
| MedCLIP zero-shot | 0.712 (0.699 to 0.725) |
| MedCLIP + our adapter | 0.838 (0.827 to 0.849) |
| MedCLIP + linear probe | 0.840 (0.829 to 0.850) |
| BiomedCLIP zero-shot | 0.774 (0.760 to 0.786) |
| BiomedCLIP + linear probe | 0.790 (0.777 to 0.802) |

- PRIMARY: adapter minus zero-shot = +0.126 (0.111 to 0.141).
- Adapter minus linear probe = -0.001 (-0.004 to 0.001): no difference.
- Adapter per finding (positives): Atelectasis 0.816 (508), Cardiomegaly 0.848 (141), Consolidation 0.782 (226), Edema 0.879 (118), Effusion 0.866 (644). Consolidation did not improve (zero-shot 0.782).
- AP views 0.788, PA views 0.862.
- Call it a "cross-dataset check". NIH labels come from text mining. It does not show clinical validity.

## 2. Second backbone on CheXpert test (10 seeds)
| Backbone | Zero-shot | Linear probe | Adapter |
|---|---|---|---|
| MedCLIP | 0.743 | 0.858 | 0.858 |
| BiomedCLIP | 0.782 | 0.816 | 0.776 |

- PRIMARY: linear probe, BiomedCLIP minus MedCLIP = -0.042 (-0.071 to -0.012).
- On BiomedCLIP the adapter is worse than the probe: -0.040 (-0.064 to -0.016). The adapter's fixed scale of 10 was set for MedCLIP and was not tuned again.
- MedCLIP was pre-trained with CheXpert images, so CheXpert favours it.

## 3. Lower image quality (macro AUC, 202 test images, descriptive)
| Condition | Adapter | MedCLIP probe | BiomedCLIP probe |
|---|---|---|---|
| Clean | 0.856 | 0.858 | 0.816 |
| JPEG 30 | 0.845 | 0.842 | 0.816 |
| JPEG 10 | 0.815 | 0.800 | 0.792 |
| 112 pixels | 0.785 | 0.774 | 0.808 |
| 56 pixels | 0.698 | 0.663 | 0.746 |
| Contrast x0.5 | 0.858 | 0.859 | 0.814 |
| Contrast x1.5 | 0.860 | 0.865 | 0.784 |

## 4. Subgroups (adapter, 202 test images, descriptive)
Female 0.851 (0.810 to 0.888), male 0.862 (0.826 to 0.895), under 65: 0.874 (0.840 to 0.908), 65 and over: 0.824 (0.783 to 0.867), AP 0.839 (0.809 to 0.865). PA has 33 images and one finding with no positive case, so no macro AUC.
