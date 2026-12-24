# Pre-declared plan U7 (all CheXpert labels) and U6 (agent that answers or refers)
Written 24 December 2026, before the new features were extracted and before any new test result.

## What validation already showed (977 images, no test image used)
- A graph learned from 18,478 reports (how the 12 diseases depend on each other) did not raise macro AUC (0.8246 without, 0.8237 to 0.8148 with) and was no better than random graphs. Dropped.
- Extra agent signals (disagreement of models, retrieved cases, a "no finding" model) did not predict errors better than the calibrated probability alone (error AUC 0.820 alone, 0.818 to 0.820 with them). Dropped. An earlier comparison looked good only because its baseline was weak.
- So the new agent rule uses the calibrated score only. Retrieved reports are shown as evidence to read; they do not change the decision.

## U7: use every labelled CheXpert image
- MedCLIP and RAD-DINO features (frozen) for all frontal CheXpert training images. Patients of our validation set are removed before training. Test patients are not in that set.
- Label heads are refitted on all of them; L2 from {0.01, 0.1, 1, 10, 100} on validation. Same rule for uncertain labels as before.
- Final model = average of the four standardised heads (two encoders x labels or reports), equal weights, or the best subset of these heads by validation AUC.
- PRIMARY: final model minus the U5 two-encoder model, macro AUC on the NIH test list (patient bootstrap 95%). Also CheXpert test.

## U6: answer or refer
- For each finding two limits are set on validation: "absent" below the score that keeps 95% sensitivity, "present" above the score that keeps 95% specificity. Between them the agent refers to a doctor.
- PRIMARY: share of decisions answered on the CheXpert test set, final model minus our old adapter, same procedure.
- Also: sensitivity and specificity reached on CheXpert test and NIH (target 0.95), so we see whether the promise holds on new data. NIH once with the same limits, and once after shifting scores to the mean and spread of the NIH images (no labels used).

## Clinical-style checks of the final model
- Sensitivity, specificity, predictive values at the validation threshold; calibration error; AUC by sex, age group and view on NIH. All with patient bootstrap intervals.
Every result is reported.
