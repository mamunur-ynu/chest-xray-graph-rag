# Bootstrap results from Kaggle Version 23 (printed in the run log, 4 decimals)

Run: Kaggle notebook fahimm2882/deep-learning, Version 23, "Successfully ran in 624.0s", CPU only.
Both patient bootstraps now use 2000 resamples (before: 300). Point estimates did not change.
`results/patient_bootstrap_ci.csv` holds these printed 4-decimal values (the full-precision CSV stays in the Kaggle output).

## Part 3.1 - test, patient bootstrap 95% intervals (2000 resamples of patients)
| variant | metric | low_95 | high_95 | paired delta low | paired delta high |
|---|---|---|---|---|---|
| MedCLIP (selected Part 1) | AUC | 0.7115 | 0.7751 | 0 | 0 |
| MedCLIP (selected Part 1) | F1 | 0.4670 | 0.5663 | 0 | 0 |
| MedCLIP + Adapter (= + Graph = Full agent) | AUC | 0.8312 | 0.8796 | 0.0787 | 0.1445 |
| MedCLIP + Adapter (= + Graph = Full agent) | F1 | 0.4520 | 0.5532 | -0.0700 | 0.0448 |

(Before, with 300 resamples: baseline AUC 0.7137-0.7730, adapter AUC 0.8305-0.8799, paired AUC gain 0.0808-0.1445, paired F1 change -0.0724 to +0.0484.)

## Part 4.6 - paired patient bootstrap, test macro AUC gap (adapter minus other), 2000 resamples
| comparison | mean gap | 95% interval |
|---|---|---|
| adapter - linear probe | -0.0084 | -0.0183 to +0.0012 |
| adapter - MLP probe | -0.0080 | -0.0150 to -0.0014 |
| adapter - zero-shot + linear residual | -0.0070 | -0.0184 to +0.0042 |
| adapter - zero-shot baseline | +0.1109 | +0.0768 to +0.1431 |

## Part 4b - retrieval paired statistics (unchanged, 20,000 bootstrap, 100,000 permutations; same as Version 20)
MRR 0.3192 -> 0.3879, gain +0.0687, interval 0.0265 to 0.1132, permutation p 0.0022.
Hit@1 0.0781 -> 0.1719, gain +0.0938, interval 0.0312 to 0.1562, exact McNemar p 0.0075.
Hit@3 gain +0.0547 (interval -0.0078 to 0.1172, p 0.1435); Hit@5 gain +0.0078 (interval -0.0391 to 0.0547, p 1.0).
