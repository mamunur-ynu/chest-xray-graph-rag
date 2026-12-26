# Plan U11: a fine-tuned third encoder, and answering more questions safely
Written 27 December 2026, before any training run and before any U11 number on a test set.

## Why
Two weaknesses are left: AP (bed-side) images at NIH (macro AUC 0.786, PA 0.839), and only 30% of the questions are answered at NIH with local limits.

## What we already know (NIH training patients only)
- On held-out patients of the NIH training list the same rule answers 49%, not 30%. The official NIH test list has more findings and more AP images than the training list. So a part of the low number comes from limits that were set on an easier group of patients.
- Published AUCs on the official NIH split for our five findings average about 0.81 to 0.82. Our 0.823 is already at that level. A large jump is not to be expected.

## Model
EVA-X (ViT-S/16 and ViT-B/16, masked-image weights of the authors, who say that test images were left out of pre-training). We fine-tune the WHOLE network, which we did not do before.
- Data: NIH official training list and CheXpert frontal training images. Left out: our 2,800 NIH validation patients, our 300 CheXpert validation patients, all test patients. Indiana is never used for training or choices.
- Input 256 x 256. Two output layers, one for the 14 NIH labels and one for the 14 CheXpert labels. Binary cross-entropy. CheXpert unsure labels as in Part 1.
- AdamW, weight decay 0.05, drop-path 0.2, layer decay 0.55 (S) and 0.65 (B), peak rate 2.5e-4 for a batch of 256, one warm-up epoch, cosine to zero, moving average of the weights. ViT-S: 8 epochs, 2 seeds. ViT-B: 5 epochs, 1 seed. The LAST averaged weights are used: no epoch is chosen.
- Score: mean over the original and the mirrored image; each output standardised on validation images.

## Choices, on validation only
Weights between the present two-hospital score and the new score: grid 0 to 1 in steps of 0.1, largest mean of the macro AUC on CheXpert validation and NIH validation. If 0 wins, the new model is not used.

## Tests
1. PRIMARY A: macro AUC on NIH AP test images, new combined model minus two-hospital model. Patient bootstrap, 95% interval.
2. PRIMARY B: share of questions answered on the NIH test list at the SAME promise (at most 5% of positives called absent, "present" only at a local probability of 0.6 or more). The limits come from 3,000 images of other patients of the same list. 20 random halves by patient. Four cells: old and new model, limits from the training list and from the same list. Reported together: findings called absent, wrong among the answers, "present" is right.
3. Secondary: NIH all, NIH PA, CheXpert test, Indiana, each finding.
4. The full trade-off curve (allowed misses 2.5% to 20%) is shown, so a reader can choose. We do not pick a looser promise to get a nicer number.

The NIH test list, the CheXpert test set and Indiana were used in earlier analyses. They are no longer untouched.
A result that shows no gain will be reported as such.

## Added on 27 December, 02:50, after part B was run with the PRESENT model (no result of the new model was known)
- Present model, limits from the same list: 40% answered (training-list limits: 29%), 4.9% of the positives called absent, 2.4% of the answers wrong.
- But the promise holds only on average. For PA images 11% of the positives (mean over findings) are called absent, for AP images 4%.
- So the final test also reports one limit per view (AP and PA apart), with 3,000 and 6,000 local images. Present model: 32% and 34% answered, and the promise holds in both groups (5% and 3 to 4%).
- Both rules will be reported for the new model, with the numbers per view next to the 40%.
