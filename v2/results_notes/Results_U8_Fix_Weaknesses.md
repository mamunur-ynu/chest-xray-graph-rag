# Results U8: repairing the known weaknesses
24 December 2026. Plan first (PreDeclared_Plan_U8_Fix_Weaknesses.md); part D was added later and is marked. The report is not changed.
New data: features of 86,524 NIH training images (28,008 patients, none in the NIH test list).

## 1. Heat maps (weakness 3): repaired for the most part
Share of images whose hottest point lies in the radiologist's box. 457 images, 407 patients, every image judged by a model that never saw its patient.
| Finding | Old adapter map | Usual box place, no image | **Taught by boxes** |
|---|---|---|---|
| Atelectasis | 0.244 | 0.172 | **0.544 (0.474 to 0.615)** |
| Pleural Effusion | 0.281 | 0.281 | **0.641 (0.565 to 0.713)** |
| Cardiomegaly | 0.966 | 0.979 | 1.000 |
- PRIMARY: mean of three findings minus usual box place +0.251 (0.209 to 0.291).
- Without the position inputs it is equally good (0.737 against 0.728), so the image content does the work.
- Still wrong in almost half of the Atelectasis images. The test starts from images where the finding is present.

## 2. A new hospital (weakness 1): repaired, at a price
NIH test list, 25,596 images. New = two-hospital model, limits set with 3,000 local images (mean of 20 draws, range in brackets).
| | U7 system, limits from CheXpert | New |
|---|---|---|
| Wrong among the answers | 9.8% | **2.4%** (1.8 to 2.8) |
| Findings called absent | 12.3% | **2.5%** (1.7 to 4.2) |
| "Present" is right | 38.2% | **64.7%** (62.5 to 65.8) |
| Calibration error | 0.091 | **0.010** |
| Decisions answered | 60.4% | 30.4% (26.2 to 35.3) |
- PRIMARY of part D, first draw: wrong answers -7.3 points (-8.0 to -6.6); findings kept +9.1 points (8.2 to 10.1).
- The price: the agent now refers about 70% of the decisions to a doctor.
- Part A alone (old "present" rule) reached the sensitivity goal (0.981 with 3,000 local images) but 28% of its answers were wrong. That is why part D exists. Part D was designed on NIH training patients after part A had been seen.
- With 100 to 300 local images the agent can say "absent" for almost no finding. About 3,000 are needed.
- CheXpert test with its own limits under the new rule: 54.5% answered, 7.5% wrong, sensitivity kept 0.935. No gain there.

## 3. AP views (weakness 2): a small gain
Label heads trained at NIH, mixed with the U7 score (weight 0.4, chosen on validation of both hospitals).
| Macro AUC | U7 model | Two-hospital model | Difference |
|---|---|---|---|
| NIH, AP view (PRIMARY) | 0.773 | 0.786 | +0.013 (0.011 to 0.016) |
| NIH, PA view | 0.829 | 0.839 | +0.010 (0.007 to 0.013) |
| NIH, age 65 to 100 | 0.793 | 0.804 | +0.011 (0.008 to 0.015) |
| NIH, all | 0.811 | 0.823 | +0.012 (0.010 to 0.013) |
| CheXpert test | 0.887 | 0.886 | -0.000 (-0.006 to 0.006) |
- AP views stay 0.05 below PA views. Not solved.
- NIH is no longer an outside test for the two-hospital model. The outside numbers are those of the U7 model.

## Limits
The NIH test images and boxes were used in earlier analyses. NIH labels come from report text and contain errors. RAD-DINO saw both data sets, without labels, in its pre-training.
