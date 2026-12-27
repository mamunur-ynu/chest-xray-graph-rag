# U11, part B: can the system answer more at the same promise?

**Question.** With local limits the two-hospital model answers only 30% of the questions at NIH. Why, and can it answer more without calling more than 5% of the positive findings absent?

**Method.** NIH test list, 25,596 images. The patients are split into two halves at random, 20 times. One half gives the images for the limits, the other half is the test. "Present" needs a local probability of at least 0.6. The plan is in `Plan_U11_Finetune_and_Answer_More.md`; the limits per view were added after the first look at part B (see the plan).

| Limits from | Answered | AP / PA | Called absent, AP / PA | Wrong answers |
|---|---|---|---|---|
| Training list, 3,000 images | 29.7% | 19.8 / 42.9% | 1.9 / 5.6% | 2.5% |
| Same list, one limit, 3,000 | 40.4% | 29.3 / 55.2% | 4.0 / 11.1% | 2.5% |
| Same list, one limit per view, 3,000 | 32.0% | 32.8 / 30.8% | 5.1 / 3.1% | 3.0% |
| **Same list, one limit per view, 6,000** | **33.8%** | 32.3 / 35.9% | 4.8 / 3.9% | 2.8% |

**What we learned**
- The limits from the training list are too careful, because those patients have fewer findings and fewer AP images (35% against 57%).
- 40% looks good, but on PA images the promise is broken (11% instead of 5%). We do not use this number as our result.
- One limit per view answers 34% and keeps the promise on average in both groups.
- More answers have a price: with one limit per view and 10% allowed misses it is 47%, with 20% it is 62%.

**Limits.** The problem was found on the test list itself, so the new rule needs a test at another hospital. It needs about 6,000 local labelled images and the view of each image. The means hold; in single splits the share called absent went up to 6.2% (AP) and 5.6% (PA).

Files: `tables/u11_refer_rules_draws.csv` (n = 0 means all images of the half), `tables/u11_tradeoff_draws.csv`, `figures/fig_view_limits.png`, `analysis/u11_tradeoff.py`.

Part A of the plan (fine-tuning a whole network) is not finished. Its result will be added here, also if there is no gain.
