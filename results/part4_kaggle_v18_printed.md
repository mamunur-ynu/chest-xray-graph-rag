# Part 4 printed output, copied from Kaggle notebook Version 18 (CPU, ran 8 min 23 s, no errors)
Source: rendered notebook output. Test numbers are reported once; every setting was chosen on validation.

## Algorithm comparison (sweep runs: 32; best setting per family chosen by validation macro AUC)
| model | selected setting | params | val AUC | test AUC | test F1 | train s |
|---|---|---|---|---|---|---|
| Zero-shot baseline (frozen, no training) | vs normal + CLAHE | 0 | 0.6620 | 0.7433 | 0.5189 | 0.0 |
| Linear probe | lr 0.003 | 2,565 | 0.8027 | 0.8624 | 0.5192 | 1.49 |
| MLP probe | hidden 512, lr 0.003 | 265,221 | 0.8112 | 0.8619 | 0.5199 | 6.46 |
| Zero-shot + linear residual | lr 0.003 | 2,565 | 0.8001 | 0.8610 | 0.5889 | 1.48 |
| Residual adapter (ours, val-selected) | hidden 512, lr 0.0002 | 525,312 | 0.8095 | 0.8539 | 0.5010 | 11.56 |

## Longer training of the val-selected adapter (hidden 512, lr 2e-4)
max_epochs 30 / patience 0 : epochs_run 30, best_epoch 24, val 0.8095, test AUC 0.8539, F1 0.501, precision 0.6693, recall 0.5445, 11.63 s
max_epochs 100 / patience 10: epochs_run 34, best_epoch 24, same metrics, 13.00 s
max_epochs 200 / patience 20: epochs_run 44, best_epoch 24, same metrics, 16.71 s
=> best epoch is 24 in all three runs; training longer does not change the result.

## Five seeds (0-4), mean and std
| model | val AUC mean (std) | test AUC mean (std) | test F1 mean (std) |
|---|---|---|---|
| Linear probe | 0.8027 (0.0001) | 0.8621 (0.0004) | 0.5252 (0.0047) |
| MLP probe | 0.8108 (0.0008) | 0.8586 (0.0019) | 0.5178 (0.0163) |
| Residual adapter (val-selected) | 0.8092 (0.0006) | 0.8545 (0.0020) | 0.5053 (0.0082) |
| Residual adapter (reported setting: hidden 128, lr 2e-4) | 0.8070 (0.0004) | 0.8551 (0.0011) | 0.5033 (0.0075) |
| Zero-shot + linear residual | 0.8000 (0.0001) | 0.8609 (0.0001) | 0.5837 (0.0049) |

## Adapter ablation (hidden 128, lr 2e-4, 30 epochs, patience 8, seed 42)
| variant | val AUC | test AUC | test F1 |
|---|---|---|---|
| reference (dropout 0.1, shift penalty 0.01) | 0.8072 | 0.8561 | 0.5050 |
| no shift penalty | 0.8072 | 0.8562 | 0.4997 |
| strong shift penalty 0.1 | 0.8071 | 0.8554 | 0.5058 |
| no dropout | 0.8071 | 0.8547 | 0.5032 |

## Paired patient-level bootstrap, test macro AUC gap (adapter minus other), 300 reps
adapter - linear probe: mean -0.0085, 95% [-0.0175, +0.0019]
adapter - MLP probe: mean -0.0078, 95% [-0.0147, -0.0008]
adapter - zero-shot + linear residual: mean -0.0072, 95% [-0.0182, +0.0043]
adapter - zero-shot baseline: mean +0.1107, 95% [+0.0763, +0.1406]
