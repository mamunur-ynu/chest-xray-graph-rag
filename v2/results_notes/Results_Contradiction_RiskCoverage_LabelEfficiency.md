# Pre-declared plan: contradiction test, risk-coverage, label efficiency
Plan written 23 December 2026, before these runs. The 202 test images were already used in earlier analyses.

## E5 Contradiction test (why did the check never fire?)
- Count, on validation and test: how often a node that can contradict a disease is retrieved, and how often its evidence is at least 0.8.
- Inject a contradiction: raise the "No Finding" similarity by k = 0, 1, 2, 3, 4, 5 training SD and record how often the check fires.

## E3 Risk-coverage (does the agent know when the model may be wrong?)
- Decision = one image and one of the five findings. Prediction = adapter score at the validation threshold. Risk = share of wrong decisions among those kept.
- Confidence C = distance of the score from the threshold in logits.
- Graph version = C + lambda x agent gate, lambda from {0, 0.25, 0.5, 1, 2, 4}, chosen by validation AURC.
- PRIMARY: test AURC of C against random rejection. SECONDARY: graph version minus C. Patient bootstrap, 95% interval. AURC: lower is better.

## Label efficiency
- Training patients: 1, 5, 10, 25, 100%. Ten seeds; both models see the same patients for each seed.
- Models: linear probe, residual adapter (128 hidden units). Same budget: learning rate from {2e-4, 1e-3, 5e-3}, early stopping, both on the full validation set (so real label use is higher than the percentage says).
- PRIMARY: test macro AUC, adapter minus linear probe, at 1% and at 5%. Interval from resampling seeds and patients. All fractions are reported.

---
# Results (added after the runs)

Check: the rebuilt agent gives the saved gates for all 202 test images (maximum difference 0.0). The saved adapter gives validation 0.807 and test 0.856.

## E5
- All 12 "excludes" edges start from one node, "No Finding". It is reached only if it is one of the 4 or 8 most similar nodes.
- Its best rank among 35 nodes is 22, on both validation and test. So it is never retrieved, and the check cannot fire on these images.
- Its evidence was at least 0.8 in 50 of 977 validation and 17 of 202 test images, so counter-evidence existed but was never read.
- Injection, test images: the check fires in 0% (k=0), 54% (k=1), 79% (k=2), 98% (k=3) and 100% (k=4). The code works; the retrieval step blocks it.

## E3 (1,010 decisions, 20.7% wrong)
- PRIMARY: AURC 0.092 for model confidence against 0.207 for random choice. Gain 0.115, 95% interval 0.097 to 0.133.
- Wrong decisions: 20.7% when all are kept, 15.8% at 80% kept, 8.3% at 50% kept.
- SECONDARY: adding the agent (lambda 0.25) changes AURC by +0.0004 (-0.0004 to 0.0013). No gain.
- Agent support alone is worse than random. In the 52 decisions with the highest support, 59.6% are wrong.

## Label efficiency (test macro AUC, mean of 10 seeds)
| Training patients | Mean images | Adapter | Linear probe | Difference (95% interval) |
|---|---|---|---|---|
| 1% | 34 | 0.796 | 0.728 | +0.068 (0.022 to 0.115) |
| 5% | 162 | 0.814 | 0.825 | -0.011 (-0.026 to 0.004) |
| 10% | 328 | 0.822 | 0.827 | -0.005 (-0.020 to 0.014) |
| 25% | 816 | 0.849 | 0.854 | -0.005 (-0.012 to 0.001) |
| 100% | 3,320 | 0.858 | 0.858 | -0.000 (-0.006 to 0.007) |

- With two primary tests, the 1% result still holds (97.5% interval 0.017 to 0.124). The 5% result shows no gain.
- Control added afterwards (exploratory): a linear correction that also starts from the zero-shot scores gets 0.770 at 1%. Adapter minus this control: +0.027 (-0.0003 to 0.055). So much of the gain comes from starting at the zero-shot scores.
- Caution: on validation the 1% gain is only +0.007 (6 of 10 seeds). Early stopping used all 977 validation images, so this is not a true 34-label setting.
- The 100% values differ slightly from the report (0.856, 0.862) because the training budget and learning-rate search are different.
