# Results U7 (all CheXpert labels) and U6 (answer or refer)
24 December 2026. Plan first (PreDeclared_Plan_U6_U7.md). All choices on validation; evaluate.py was run once on the test sets. The report is not changed.

## U7: 190,050 labelled images instead of 3,320
| Model, macro AUC | Validation | CheXpert test | NIH test list |
|---|---|---|---|
| MedCLIP + labels | 0.822 | 0.875 | 0.797 |
| MedCLIP + report text (18,478 images) | 0.815 | 0.867 | 0.802 |
| RAD-DINO + labels | 0.814 | 0.878 | 0.795 |
| RAD-DINO + report text | 0.805 | 0.858 | 0.791 |
| U5 model (3,320 labels, reports, both encoders) | 0.825 | 0.877 | 0.808 |
| **Final: first three heads averaged** | **0.827** | **0.887** | **0.811** |
| Old adapter | 0.807 | 0.856 | 0.787 |

- PRIMARY, NIH: final minus U5 model +0.003 (95% interval 0.002 to 0.005). Clear but very small.
- CheXpert: final minus U5 model +0.010 (0.003 to 0.016).
- Final minus old adapter: CheXpert +0.030 (0.020 to 0.042), NIH +0.024 (0.021 to 0.027).
- Report text (18,478 images) against labels (190,050 images), same encoder: CheXpert -0.008 (-0.016 to -0.000), NIH +0.004 (0.003 to 0.006). So with ten times fewer images, report text comes close on CheXpert and is slightly better on NIH.
- 57 times more labels gave only small gains. The frozen encoders are now the limit.

## U6: answer or refer
- PRIMARY, CheXpert: decisions answered 53.9% against 50.2% for the old adapter, +3.7 points (1.3 to 6.2).
- NIH, same limits: answered 60.4%, wrong 9.8% (old adapter 55.4% and 13.6%). But the final model keeps less sensitivity than the adapter: 0.877 against 0.896 (-0.020, -0.028 to -0.012).
- The promised 0.95 sensitivity is not reached on new data. Shifting the scores to the new data set (no labels) brings it to 0.963, but then specificity falls to 0.887 and 22.4% of the answers are wrong. There is no free fix.

## Retrieval with the corrected report rules (replaces the U4 numbers)
Case retrieval MAP 0.723, fixed list 0.679, difference +0.044 (0.022 to 0.068), 146 queries.

## Removed after testing
The note "similar cases disagree" never appeared in 544 test answers, and in 362 of 77,257 NIH answers (0.5%). Where it appeared, errors were fewer (3.3% against 9.9%). It was removed: a check that does not find errors gives false trust.

## Tables
cxr_agent/results/: auc.csv, answer_or_refer.csv, clinical.csv, subgroups_nih.csv, retrieval_map.csv, l2_validation.csv, head_subsets_validation.csv. Limits and weaknesses: cxr_agent/MODEL_CARD.md.
