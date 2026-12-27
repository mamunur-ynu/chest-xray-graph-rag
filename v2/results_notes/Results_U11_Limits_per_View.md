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

# U11, part A: training a whole network

**Method.** EVA-X (Vision Transformer with chest X-ray pre-training, no labels). All weights trained on 77,550 NIH training images and 190,050 CheXpert images: ViT-S with two seeds (8 epochs), ViT-B with one seed (5 epochs), last averaged weights. Mean of the three, joined with the two-hospital score. Weight chosen on validation only: 0.8 for the new networks. Kaggle, two T4 GPUs, 8.7 hours. No choice was changed after the plan.

| Test images | Two-hospital model | New networks alone | Joined | Gain (95% interval) |
|---|---|---|---|---|
| **NIH AP (PRIMARY A)** | 0.786 | 0.805 | **0.806** | **+0.019 (0.016 to 0.023)** |
| NIH PA | 0.839 | 0.854 | 0.854 | +0.016 (0.011 to 0.020) |
| NIH all | 0.823 | 0.839 | 0.839 | +0.017 (0.015 to 0.019) |
| CheXpert test | 0.886 | 0.888 | 0.891 | +0.005 (-0.006 to 0.015) |
| Indiana | 0.935 | 0.942 | 0.943 | +0.008 (0.004 to 0.013) |

**Answers on the NIH test list (PRIMARY B, 5% promise, 20 random halves)**

| Limits | Model | Answered | Called absent AP / PA | Wrong |
|---|---|---|---|---|
| Training list, 3,000 | two-hospital / joined | 29.7% / 32.5% | 1.9 / 5.6% and 2.6 / 4.8% | 2.5% / 2.1% |
| Same list, one limit, 3,000 | two-hospital / joined | 40.4% / 44.4% | 4.0 / 11.1% and 4.3 / 11.3% | 2.5% / 2.4% |
| Same list, per view, 3,000 | two-hospital / joined | 32.0% / 36.1% | 5.1 / 3.1% and 5.2 / 4.0% | 3.0% / 2.9% |
| **Same list, per view, 6,000** | two-hospital / **joined** | 33.8% / **36.8%** | 4.8 / 3.9% and **4.9 / 4.2%** | 2.8% / 2.7% |

With the last rule the joined model answered more in 20 of 20 halves (+3.0 points on average).

**What this does not show.** The gap between AP and PA images stays at 0.05, because both improve. The gain on the CheXpert test is not clear. All three test sets were used before. In single halves up to 6.7% (AP) and 6.4% (PA) of the positives were called absent. The case search, the report sentences and the maps still use the two frozen encoders.

Files: `tables/u11_whole_network_*.csv` (typed from the printed output of the private Kaggle run and checked against our own run of the two-hospital model), `figures/fig_whole_network.png`, `analysis/u11_*.py`.
