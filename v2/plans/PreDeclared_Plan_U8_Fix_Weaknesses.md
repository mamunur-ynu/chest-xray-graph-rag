# Pre-declared plan U8: repair the known weaknesses
Written 24 December 2026, before the new NIH features were extracted and before any result below.

Weaknesses found in U5 to U7: (1) limits set at one hospital miss findings at another (NIH sensitivity kept 0.877, target 0.95) and probabilities do not transfer; (2) weaker on AP views (macro AUC 0.773 against 0.829 for PA); (3) heat maps point to the right place only for the heart.

## A. Local calibration (weakness 1)
- Data: NIH official training list (its patients are not in the NIH test list). Patients are drawn at random until n images are reached: n = 100, 300, 1,000, 3,000, 10,000; 20 draws each.
- The final model of U7 is not changed. Only the two limits per finding are set again on the local images, with a finite-sample correction (the k-th smallest positive score with k = floor(0.05 x (positives + 1)); if k = 0 the finding is never called absent; the same for negatives). Probabilities are recalibrated with one slope and one intercept per finding.
- PRIMARY: mean sensitivity kept on the NIH test list with n = 3,000. Success = at least 0.94. Also: specificity kept, share answered, error, calibration error, for every n.

## B. Learning from a second hospital (weakness 2)
- New label heads on NIH training images for both encoders. 10% of the NIH training patients are kept out as NIH validation. L2 from {0.01, 0.1, 1, 10} on NIH validation.
- Two-hospital model = weighted average of the U7 score and the NIH-head score; weight from 0 to 1 in steps of 0.1, chosen by the mean of CheXpert validation AUC and NIH validation AUC.
- PRIMARY: macro AUC on AP images of the NIH test list, two-hospital model minus U7 model. Also all NIH, PA, age 65+, and the CheXpert test (must not fall by more than 0.01).
- NIH is then no longer an outside test for this model. We say so.

## C. Heat maps that learn from boxes (weakness 3)
- 457 NIH images with radiologists' boxes for Atelectasis, Cardiomegaly and Effusion. RAD-DINO 12 x 12 grid. For each finding a logistic model per grid cell: is this cell inside the box? Inputs: the cell's features plus its position (x, y, x2, y2, xy).
- 5 folds by patient; L2 chosen inside the training folds only. Every image is judged by a model that never saw its patient.
- PRIMARY: pointing game (hottest cell inside the box), mean of the three findings, box-trained map minus "usual box place" from the same training folds.
- Also: the same without position, each finding alone, share of map energy in the box.

Every result is reported, also if a repair fails. NIH test images and boxes were used in earlier analyses, so they are not untouched.

## Part D, added after parts A to C were seen
Part A met its sensitivity goal (0.981 with n = 3,000) but made many false "present" answers: 28% of the answers were wrong on the NIH test list. So the rule for "present" is changed. It was developed only on the 10% NIH training patients kept out as validation (8,974 images, half to set the limits and half to check, 40 random splits).
- New rule: "absent" as in part A (95% local sensitivity). "Present" only when the locally calibrated probability is at least 0.6. Between the two: refer.
- On NIH validation this gave 48.6% answered, 1.2% wrong, sensitivity kept 0.953, and "present" right in 68.5% of cases. (With the 95% specificity rule: 54.5%, 8.9%, 0.953, 34.6%.)
- Test, run once: two-hospital model, 3,000 local images drawn from the NIH validation patients, 20 draws; NIH test list. Compared with the U7 system with its old limits. PRIMARY: share of answers that are wrong. Sensitivity kept must stay at least 0.94.
