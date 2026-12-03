# Part 4b printed output, Kaggle Version 20 (CPU, 535 s, no errors)

Transcribed from the printed log of the last cell (the raw CSV files retrieval_paired_stats.csv/json and retrieval_per_query.csv were written in /kaggle/working of that run; only the printed table was copied here).
The five scoreboard lines of the same run print OK (0.7433, 0.8561 expected 0.8560, 0.0000, 0.3192, 0.3879; 128 scored, 74 left out).

PART 4b RETRIEVAL PAIRED STATISTICS (agent minus graph-only, same queries)

| metric | n | graph | agent | difference | patient bootstrap 95% | permutation p | agent better / graph better / tied | exact McNemar p |
|---|---|---|---|---|---|---|---|---|
| MRR | 128 | 0.3192 | 0.3879 | +0.0687 | 0.0265 to 0.1132 | 0.0022 | 24 / 24 / 80 | n/a |
| Hit@1 | 128 | 0.0781 | 0.1719 | +0.0938 | 0.0312 to 0.1562 | 0.0075 | 15 / 3 / 110 | 0.0075 |
| Hit@3 | 128 | 0.4141 | 0.4688 | +0.0547 | -0.0078 to 0.1172 | 0.1429 | 12 / 5 / 111 | 0.1435 |
| Hit@5 | 128 | 0.7109 | 0.7188 | +0.0078 | -0.0391 to 0.0547 | 1.0000 | 5 / 4 / 119 | 1.0000 |

Reading: MRR was declared the main metric; the other rows are secondary and no multiple-testing correction was applied. The analysis was added after the first results were seen (post hoc). 20,000 patient-cluster bootstrap resamples, 100,000 sign-flip permutations. For MRR the same number of images got a higher (24) and a lower (24) reciprocal rank; the gain comes from larger upward moves.
