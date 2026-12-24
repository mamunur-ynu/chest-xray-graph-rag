# Pre-declared plan: U1 whole-network training, U2 report-grounded graph
Written 23 December 2026, before these runs.

## U1
- Networks: small CNN (from zero), DenseNet121 from zero, DenseNet121 from ImageNet, ViT-B/16 from ImageNet, MedCLIP ResNet50 with its last block trained.
- Same 3,320 training, 977 validation and 202 test images and the same five labels. Learning rate from {3e-5, 1e-4, 3e-4} with seed 0 by validation AUC, then seeds 1 and 2. At most 15 epochs, early stopping on validation.
- PRIMARY: the network with the best mean validation AUC, minus the linear probe, in test macro AUC. Mean score of three seeds, patient bootstrap 95% interval.
- Also reported: every network, training time, trained weights, learning curves.

## U2
- Finding labels: an affirmed mention in the report, fixed word rules with a negation rule. A finding is used if it has at least 100 affirmed reports outside validation and test patients.
- Before training, 100 sentences are checked by hand. A finding with precision under 0.8 is dropped or its rule is corrected, before any test result is seen.
- One logistic classifier per finding on frozen MedCLIP features. Validation patients and test patients are excluded. Penalty chosen by patient-grouped cross-validation.
- Node evidence = the classifier's score. Graph rule = the same rule as before (0.5 x disease node + 0.5 x supporting findings).
- Test 1 (evidence): share of "indicates" edges whose evidence points the right way, old against new, on validation.
- Test 2 (PRIMARY): macro AUC of supporting-finding evidence for the five findings on test, new minus old, patient bootstrap.
- Test 3: does the graph add to the adapter? Fusion weight chosen on validation; 0 is allowed.
- Controls: 1,000 random graphs with the same number of edges, and shuffled evidence.
- Every result is reported, also a null result.
