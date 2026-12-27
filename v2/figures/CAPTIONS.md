# Captions for the new figures (24 December 2026)
Ready for the report later. The report itself has not been changed.

**fig_retrieval_audit.png.** The old graph + agent retrieval beats the graph alone, but it does not beat a system with no graph or a fixed list, and it loses to a blind bonus. (a) Difference in MRR on 128 test queries. (b) Pre-declared test of the corrected ranker, which uses no graph, on 146 test queries over 12 diseases: no clear MRR gain (-0.016, 95% interval -0.050 to 0.017), MAP +0.067 (0.042 to 0.092). Bars are 95% patient-bootstrap intervals. MRR was the primary measure.

**fig_findings_reliability.png.** The adapter helps some findings and hurts one. (a) Test AUC of the adapter minus zero-shot MedCLIP, 202 test images, 95% patient-bootstrap intervals. Atelectasis gets worse (-0.070). (b) Predicted probability against observed rate, five findings pooled. On the test set most points lie above the line, so the model underestimates risk there. Findings are more common in the test set (mean 0.276) than the model predicts (mean 0.204). Bars are 95% Wilson intervals that treat pooled predictions as independent, so they are somewhat too narrow. The adapter's training was stopped using the validation set, so its validation curve may look slightly too good.

**fig_feature_map.png.** The adapter hardly changes how images group by finding. t-SNE of 977 validation images before and after the adapter; orange marks images with the finding. The neighbour AUC uses the 15 nearest images of other patients in the full feature space (mean 0.754 before, 0.756 after). t-SNE distances and shapes have no direct meaning.

**fig_learning_curves.png.** Pre-trained networks reach their best validation AUC early; the small CNN trained from zero is still low after 15 epochs. Three seeds per network at the learning rate chosen on validation. Dots mark the kept epoch.

**fig_view_limits.png.** Limits for AP and PA images. (a) Positive findings called absent with one limit for all images or one for each view (6,000 local images, promise 5%). (b) Questions answered when more misses are allowed, one limit for each view. Mean of 20 random halves of the NIH test patients; bars show one standard deviation.

**fig_whole_network.png.** The two-hospital model with and without the trained EVA-X networks. (a) Macro AUC with 95% patient-bootstrap intervals. (b) Questions answered on the NIH test list, one limit for each view (6,000 local images), mean and standard deviation over 20 random halves.
