# Pre-declared plan U5: are the heat maps right, a bigger outside test, and a stronger image encoder
Written 24 December 2026, before any of these features were extracted.

## Data
- NIH ChestX-ray14, official test list (about 25,600 images). Until now we used a 5,606-image sample.
- NIH boxes drawn by radiologists for Atelectasis, Cardiomegaly and Effusion (BBox_List_2017.csv). These are the only three of our five findings that have boxes. No box is used for training or for choosing a setting.
- CheXpert: the same train, validation and test images, and the same 18,478 report studies as in U4.

## Encoders (both frozen)
- MedCLIP ResNet50 (ours). RAD-DINO ViT-B/14 (Microsoft; Perez-Garcia et al., arXiv 2401.10815).
- Known overlap: by its model card RAD-DINO was pre-trained, without labels, on CheXpert (223,648 images, which matches train plus the official validation images we test on) and on NIH (112,120 images, so our NIH test too). Its results are therefore an upper reference and not a clean outside test. MedCLIP also saw CheXpert, but not NIH as far as we know.

## Tests
1. PRIMARY (explainability): pointing game. Is the hottest pixel of the class map inside the radiologist's box? MedCLIP + report-trained probe (U4 model B) minus a centre-prior baseline = for each finding, the hottest pixel of the MEAN map of that finding over all other boxed images (same place for every patient). Mean over three findings, patient bootstrap 95% interval.
2. Also: share of map energy in the box, the adapter's gradient map, the zero-shot map, RAD-DINO's map, and a shuffled map (another patient's map, same finding).
3. Scale: macro AUC of five findings on the official NIH test list: B minus A, (A+B)/2 minus A, adapter minus zero-shot, patient bootstrap. Images that were in the earlier sample are also removed in a second analysis.
4. Encoder: the same linear recipes A and B on RAD-DINO features. L2 chosen on validation from {0.01, 0.1, 1}; feature = CLS, mean patch, or both, chosen on validation. CheXpert test and NIH test, RAD-DINO minus MedCLIP.
5. Case retrieval (U4 recipe) with RAD-DINO features, MAP on the 146 test queries.
Every result is reported, also if the heat maps lose to the centre baseline.

## Changes made after validation, before any test result
- For RAD-DINO the best L2 was at the edge of the grid (1), so 3, 10, 30 and 100 were added, on validation only.
- Added: the average of the MedCLIP model and the RAD-DINO model (equal weights, standardised scores), compared with MedCLIP (A+B)/2.
- The RAD-DINO heat map uses its mean-patch model, because only that part has a place in the image.
- Added second baseline for the pointing game: the hottest point of the average BOX of the other patients. It uses box positions, so it is a strong baseline.
