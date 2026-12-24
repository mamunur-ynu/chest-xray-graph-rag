# Results U4: case-based RAG over real radiology reports
24 December 2026. The plan was written first (PreDeclared_Plan_U4_Case_RAG.md). The tests were run once. The report is not changed.

## 1. Retrieval: ranking 12 diseases (146 test images)
| System | MAP | MRR | Hit@3 |
|---|---|---|---|
| Old graph + agent | 0.412 | 0.483 | 0.630 |
| 100 random reports (control) | 0.672 | 0.845 | 0.840 |
| Fixed prevalence list | 0.679 | 0.849 | 0.842 |
| **Case retrieval, 100 reports of similar patients** | **0.725** | 0.847 | 0.877 |
| Learned ranker (CheXpert labels) | 0.743 | 0.846 | 0.877 |

- PRIMARY: case retrieval minus old system, MAP +0.313 (95% interval 0.269 to 0.358).
- Minus the fixed list: MAP +0.046 (0.024 to 0.068). MRR -0.002 (-0.030 to 0.027), no gain.
- Minus random reports: MAP +0.053 (0.032 to 0.076). So the similarity search itself matters.

## 2. Diagnosis: five findings, macro AUC
| Model | CheXpert test | NIH, 5,606 images |
|---|---|---|
| A: 3,320 CheXpert labels | 0.863 | 0.840 |
| B: report text only | 0.866 | 0.848 |
| A and B averaged | 0.869 | 0.847 |
| Case evidence alone | 0.853 | 0.821 |

- B minus A: CheXpert +0.004 (-0.009 to 0.016), inside the "about equal" rule. NIH +0.008 (0.003 to 0.013).
- Average minus A: CheXpert +0.006 (-0.001 to 0.013), not clear. NIH +0.006 (0.004 to 0.009).
- On validation, report text and labels are about equal at the same number of images (0.813 and 0.810 at 3,320).

## 3. What we may claim
- The old graph evidence was wrong. Real reports of similar patients give evidence that ranks diseases better than the old system, a fixed list and random reports.
- With the same or a somewhat larger number of images, report text can replace the CheXpert training labels for this linear model. (Later result: 190,050 labelled images beat 18,478 reports slightly on CheXpert, but not on NIH. See Results_U6_U7.md.)

## 4. What we may not claim
- Retrieval does not raise AUC. A classifier trained on the same reports ranks equally well (MAP 0.725). The gain from retrieval is evidence a person can read.
- Agreement between the classifier and the cases did not find errors better than the classifier's own margin (validation). No new agent claim.
- The knowledge graph itself is still not shown to help. That is U2.

## 5. Limits
- Test images were used in earlier analyses. MAP was chosen after an earlier test showed that MRR favours a fixed list.
- Word rules are noisy. Checked on 324 images: kappa 0.94 for Edema, but only about 0.2 for Pneumonia (u4_rule_check.csv shows the plain rules).
- 324 labelled images helped choose which rules skip doubt words, so B is not completely label-free.
- NIH labels were also mined from report text, so they are noisy too.
- Report text has its own data licence. Do not publish it or put it on the public website.

## 6. Correction, 24 December, after an audit
Automatic tests of the report reader found two mistakes in the word rules:
- "The heart is not enlarged" was read as Cardiomegaly (and "the mediastinum is not widened" as Enlarged Cardiomediastinum). The word "not" stood inside the matched phrase, where the negation rule did not look.
- "Pericardial effusion" was read as Pleural Effusion.
Effect: 84, 13 and 7 of the 18,478 reports change. On validation the report model stays at 0.815 to 0.816 (0.8154 before, 0.8155 after). Corrected test numbers: case retrieval MAP 0.723 (0.725 above), minus the fixed list +0.044 (0.022 to 0.068); report model B 0.867 on CheXpert (0.866 above) and 0.802 on the NIH test list. No conclusion changes.

A second check explains why report text teaches as well as the CheXpert labels. On 324 training images with both, the rules say "present" and the label says "absent" 257 times (12 diseases). In 200 of these (78%) the disease is stated in the findings section and not in the impression. The CheXpert labels are made from the impression only.
