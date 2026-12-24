# Retrieval audit (E1) and pre-declared plan
Written 23 December 2026, before the redesigned system was run on the test images.

## 1. What was checked
The graph-only ranking was rebuilt from the saved Part 1 files. It gives the report's numbers exactly (MRR 0.3192, Hit@1 0.0781, Hit@3 0.4141, Hit@5 0.7109). Agent flags come from `agent_traces_test.json` and give the report's agent MRR (0.3879).

## 2. Findings on the 128 test queries (post hoc, exploratory)
| System | MRR |
|---|---|
| Graph only (report) | 0.319 |
| Graph + agent (report) | 0.388 |
| No graph, disease text similarity only | 0.384 |
| Fixed list by training prevalence, ignores the image | 0.386 |
| Graph + agent flags shuffled between images (1,000 shuffles, mean) | 0.517 |
| Graph + the same bonus to all five target diseases, no evidence | 0.634 |

- Agent minus no-graph: +0.004, 95% interval -0.049 to 0.056, p = 0.88.
- The bonus can only go to the five target diseases, and the correct answers are always among those five. So a bonus raises MRR even with no evidence.
- With all 12 disease labels counted as correct answers (146 queries), agent minus graph is +0.007 (-0.037 to 0.050), p = 0.77.
- Atelectasis is present in 13.7% of flagged images and 69.4% of unflagged images. The flag points the wrong way.

## 3. Root cause (train and validation only)
Graph evidence uses raw image-text cosine. On validation its five-label macro AUC is 0.353, below chance (0.5). Part 1 had already rejected raw cosine for diagnosis (validation 0.365) and used "vs normal". The graph part did not. Only 8 of 25 "indicates" edges point the right way on training images.
Subtracting the normal prompt gives 0.559 on validation without the graph: better, still weak.

## 4. What is NOT affected
Diagnosis: 0.743 -> 0.856, linear probe 0.862. These do not use the raw graph evidence, because the selected graph weight is 0.

## 5. Pre-declared plan for the corrected retrieval test
- Task: rank 12 diseases. Correct answers = all of the 12 that are positive.
- System A: 12-label logistic regression on the frozen features, L2 = 0.1 chosen by patient-grouped 5-fold CV on train. Validation MRR 0.847.
- Baseline B: fixed training-prevalence list. Validation MRR 0.729.
- Graph version: propagation strength chosen by train CV. It chose 0, so no graph gain is claimed.
- Primary comparison: A minus B in test MRR, patient bootstrap 95% interval and paired permutation test. Run once. Reported whatever the result.
- Secondary: MAP, Hit@1/3/5, macro AUC over diseases with at least 5 test positives.
- Disclosure: the test images were already used in earlier analyses, so this is not an untouched test set.

## 6. Result of the pre-declared test (run once, added after section 5)
| System (146 queries, 12 labels) | MRR | MAP | Hit@1 | Hit@3 | Hit@5 |
|---|---|---|---|---|---|
| A learned ranker | 0.833 | 0.746 | 0.740 | 0.897 | 0.966 |
| B fixed prevalence list | 0.849 | 0.679 | 0.801 | 0.843 | 0.938 |

- PRIMARY (MRR): A minus B = -0.016, 95% interval -0.050 to 0.017, p = 0.34. No gain shown.
- Secondary (MAP): A minus B = +0.067, 95% interval 0.042 to 0.092.
- Macro AUC over the 9 diseases with at least 5 test positives: 0.815.
- MRR only looks at the first correct disease. Lung Opacity is positive in 117 of 202 test images, so a fixed list does well on it.
