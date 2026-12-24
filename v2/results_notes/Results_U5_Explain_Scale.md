# Results U5: heat maps, a bigger outside test, a second encoder
24 December 2026. Plan first (PreDeclared_Plan_U5_Explain_Scale.md), tests run once. The report is not changed.

## 1. Are the heat maps right? (457 NIH images with radiologists' boxes, 407 patients)
Share of images where the hottest point is inside the box:
| Map | Atelectasis | Cardiomegaly | Effusion | Mean |
|---|---|---|---|---|
| Zero-shot MedCLIP | 0.217 | 0.000 | 0.216 | 0.144 |
| Report probe (B) | 0.233 | 0.966 | 0.203 | 0.467 |
| Our adapter | 0.244 | 0.966 | 0.281 | 0.497 |
| RAD-DINO report probe | 0.200 | 1.000 | 0.353 | 0.518 |
| Baseline: mean heat map of other patients | 0.083 | 0.959 | 0.033 | 0.358 |
| Baseline: usual box place, no image | 0.200 | 0.986 | 0.353 | 0.513 |

- PRIMARY: report probe minus mean-map baseline +0.109 (95% interval 0.078 to 0.141).
- But report probe minus usual box place: -0.046 (-0.088 to -0.003). It loses.
- Training matters: the untrained (zero-shot) map never points at the heart for Cardiomegaly; the adapter's map does in 97% of images.
- Honest reading: Cardiomegaly is easy because the heart is always in the same place. For Atelectasis and Effusion the peak is outside the box in about 7 to 8 of 10 images. The maps must not be sold as exact locations.
- One known reason: MedCLIP's grid is only 7 x 7, so one cell covers 146 x 146 pixels.

## 2. Bigger outside test: NIH official test list (25,596 images, 2,797 patients)
| Model | CheXpert test (202) | NIH test list (25,596) |
|---|---|---|
| Zero-shot MedCLIP | 0.743 | 0.678 |
| Our adapter | 0.856 | 0.787 |
| MedCLIP, CheXpert labels (A) | 0.863 | 0.788 |
| MedCLIP, report text (B) | 0.866 | 0.802 |
| RAD-DINO, report text | 0.857 | 0.791 |
| **Average of both encoders, labels + reports** | **0.877** | **0.808** |

- Adapter minus zero-shot on NIH: +0.109 (0.100 to 0.119).
- Report text minus labels on NIH: +0.014 (0.011 to 0.016). On CheXpert +0.004, not clear.
- Two encoders minus our adapter: CheXpert +0.021 (0.007 to 0.034), NIH +0.021 (0.017 to 0.024).
- Two encoders minus MedCLIP with labels + reports: NIH +0.011 (0.008 to 0.013); CheXpert +0.008 (-0.003 to 0.020), not clear.
- Without the 1,293 images from the earlier sample the numbers stay the same to within 0.001.

## 3. What changes from earlier statements
- The adapter's NIH number was 0.838 on the 5,606-image sample. On the official test list it is 0.787. Use the bigger test in the report.
- RAD-DINO alone is not better than MedCLIP here. The gain comes from averaging.
- RAD-DINO does not improve case retrieval (MAP 0.726 against 0.725).

## 4. Limits
- RAD-DINO's pre-training (no labels) used CheXpert and NIH images, very likely including our test images. So the two-encoder result is not a clean outside test. The MedCLIP rows do not have this problem on NIH, as far as we know.
- NIH labels are mined from reports by software and are noisy.
- The CheXpert test images were used in earlier analyses.
- The equal-weight average was added after validation and before the test.
