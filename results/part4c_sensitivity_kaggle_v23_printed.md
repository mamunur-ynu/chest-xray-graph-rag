# Part 4c - sensitivity of the agent retrieval gain to the two hand-set numbers (Kaggle Version 23, printed)

The agent adds a bonus b when a finding supports a disease and a penalty p when something contradicts it.
Primary values (fixed numbers written in the code; nothing in the code tunes them): b = 0.10, p = 0.20.
Graph only: validation MRR 0.2594 (751 queries) | test MRR 0.3192 (128 queries).

| bonus b | penalty p | val MRR | val gain | test MRR | test gain |
|---|---|---|---|---|---|
| 0.00 | any (0.0-0.3) | 0.2594 | +0.0000 | 0.3192 | +0.0000 |
| 0.05 | any (0.0-0.3) | 0.3206 | +0.0612 | 0.3604 | +0.0412 |
| 0.10 | any (0.0-0.3) | 0.3476 | +0.0883 | 0.3879 | +0.0687 |
| 0.20 | any (0.0-0.3) | 0.3589 | +0.0996 | 0.3879 | +0.0687 |

All 16 grid rows were printed; the four penalty values give identical numbers for every bonus value.

- Primary (b = 0.10, p = 0.20): validation gain +0.0883, test gain +0.0687.
- Best on validation (b = 0.20, p = 0.00): validation gain +0.0996, test gain +0.0687 (same test gain as the primary setting).
- Grid settings with a gain above 0: 12 of 16 on test and 12 of 16 on validation (the 4 failures are b = 0, which is the graph-only system).
- Agent checks: support flags 867 (977 validation images) and 219 (202 test images). **Counter-evidence flags: 0 on both.**

What this means (honest reading)
1. The retrieval gain is not a lucky choice of constants: it appears on 751 validation queries as well as on 128 test queries, and the validation-best setting gives the same test gain.
2. The gain comes only from the support bonus. The contradiction penalty never fired, so it contributed nothing in our data. The agent "checks conflicts" in code, but on these images no conflict was found.
3. This is a prototype result, not a clinical claim.
