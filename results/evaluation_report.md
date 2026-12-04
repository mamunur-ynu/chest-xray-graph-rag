# Verified cached-feature evaluation

Baseline: vs_normal + CLAHE. Part 1's exact selected ZS_SCORES are preserved.
Train / validation / test: 3320 / 977 / 202 images, with disjoint patients.
The frozen backbone is never retrained here. The residual multilabel adapter uses training labels only.
Adapter epoch, graph fusion weights, and every classification threshold are selected on validation only.
Five ablations separate adapter, graph and agent contributions. Zero fusion weights mean that validation rejected that addition.

## Test diagnosis results
```csv
variant,AUC,F1,Precision,Recall
MedCLIP (selected Part 1),0.7433214528232941,0.5188952160232491,0.41804741729966055,0.7404880952380953
MedCLIP + Graph,0.7433214528232941,0.5188952160232491,0.41804741729966055,0.7404880952380953
MedCLIP + Adapter,0.8560226280803629,0.5049978981741996,0.6701499611499612,0.5133988095238096
MedCLIP + Adapter + Graph,0.8560226280803629,0.5049978981741996,0.6701499611499612,0.5133988095238096
Full agent workflow,0.8560226280803629,0.5049978981741996,0.6701499611499612,0.5133988095238096
```
The full model's macro AUC is higher than the selected baseline by 0.1127.
The paired patient-bootstrap 95% interval for the AUC difference is [0.0787, 0.1445].
This descriptive result is not a guarantee of generalization. No test-set result is used for model selection.

## Retrieval results
```csv
variant,queries,excluded_no_target_positive,candidate_pathologies,MRR,MAP,Hit@1,Hit@3,Hit@5
Graph,128,74,12,0.31918430961399713,0.3072708483645983,0.078125,0.4140625,0.7109375
Agent evidence reranking,128,74,12,0.38790330762987013,0.3524379208754208,0.171875,0.46875,0.71875
```
Relevance is defined only for the five labelled target diseases. Other pathologies are distractors, not adjudicated negatives.
Queries with no positive target label are excluded and counted explicitly. Missing relevant labels count as misses.
These are pathology-label retrieval metrics, not validation of factual graph paths or report retrieval.

## Explanation and agent checks
The agent is a deterministic evidence workflow, not an autonomous LLM planner.
Second-round retrieval widens seeds and depth and recomputes support, contradictions and final evidence.
Untrained GAT parameters, false IoU measurements and unconditional seed acceptance have been removed.
Retrieved signs are candidate medical knowledge; they are never described as observed X-ray findings.
Ground-truth labels are stored separately for evaluation and are never passed to explanations.
Optional LLM wording is disabled by default. An enabled LLM can still make errors even if its evidence inventory is checked.

## Limits
- The graph's existing edges are unverified, and the graph is small.
- Validation tuning can overfit; a larger external cohort is needed.
- Pretraining overlap with CheXpert is possible and has not been independently ruled out.
- Cached Grad-CAM explains only the frozen baseline, not the adapter or graph agent. No lesion localization score is claimed.
- Original X-rays available for 0 qualitative cases; cached overlays available for 10.
- Image-report retrieval and clinical explanation quality require separate evaluation; they are not established by these metrics.
- 121/202 test images have at least one full-model binary label error.

Research prototype only; not for clinical use.
