# Pre-declared plan U9: a clean outside hospital, fewer local labels, and a check of the word rules
Written 24 December 2026, before any Indiana (Open-I) image or report was opened.

Open points after U8: no outside test for the two-hospital model; about 3,000 local labelled images needed; AP views weaker; word rules never checked against human codes on a large set; the full path from image file to answer (with the location) not run on a GPU.

## Data
Indiana University chest X-rays (Open-I): about 3,900 reports, coded by hand with MeSH terms. Frontal images only. One report = one patient. It is not in the pre-training list of RAD-DINO and was not used in this project. Labels: Atelectasis, Cardiomegaly, Consolidation, Pulmonary Edema, Pleural Effusion in the hand codes.
A finding with fewer than 10 positive images is reported but left out of the averages.

## A. Outside test, run once
- PRIMARY: macro AUC of the two-hospital model minus the old adapter, bootstrap over patients, 2,000 draws.
- Also: U7 model, each finding, and answered / wrong / sensitivity kept with the limits of CheXpert and of NIH, unchanged.

## B. Fewer local labels
- New rule: the calibration of the source hospital is the starting point (a prior), local labels only correct it. "Absent" limit: expected share of missed positives at most 5%, computed from the probabilities of the local images. "Present": probability of at least 0.6.
- Developed on NIH training images only (source: CheXpert). Strength of the prior chosen there. Then tested on Indiana with 0, 100, 300 and 1,000 labelled local images, 20 draws, tested on the other images.
- PRIMARY: with 300 images, share of wrong answers and sensitivity kept, new rule against the U8 rule.

## C. AP views
Heads trained on AP images only, for AP images. Chosen on the validation patients of both hospitals; the NIH test list is used only if validation shows a gain.

## D. Word rules
Precision and recall of the word rules (unchanged) for the five findings against the hand codes, all reports.

## E. Full path
The package itself reads every image file on Kaggle, and predict.py answers for a few files.

Every result is reported, also a failure.

## C2, added before any Indiana result, after NIH validation showed the first AP heads
If the AP heads do not help on validation, one more idea for AP views: a small network with one hidden layer (256 units, dropout, 3 seeds averaged) on both frozen feature vectors, taught by the training images of both hospitals. Number of epochs and mixing weight are chosen on the validation patients of both hospitals (mean of the two macro AUCs). NIH test and CheXpert test are used once, and Indiana is the outside test. PRIMARY for C2: macro AUC on AP images of the NIH test list, against the two-hospital model.

## F, added while the Indiana images were being read
Heat maps for Atelectasis and Effusion: (1) smooth the map before the peak is taken; amount of smoothing chosen on the other four folds. (2) Show a location only if the map is sure (highest cell probability above a limit); the limit is chosen on the other four folds so that at least half of the images keep a location. Same 457 boxed images, same folds. PRIMARY: mean of Atelectasis and Effusion, share of peaks in the box, smoothed minus not smoothed.
