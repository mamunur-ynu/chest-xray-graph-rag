# Part 1 output: MedCLIP backbone, dataset and knowledge graph

Project: Agentic Graph-RAG for Explainable Visual-Textual Chest X-ray Diagnosis
Author: Md Mamunur Rashid Mamun, Yunnan University

## Files

| File | Content |
|---|---|
| splits.csv | not in this repository: it lists CheXpert patient numbers and labels, which come under the CheXpert licence |
| image_embeddings.npz | paths, split, embeddings [N, 512] (chosen setting), embeddings_no_clahe, embeddings_clahe, use_clahe, zero_shot_scores [N, 5], score_method, scores for every setting, class_names, labels |
| baseline_zero_shot_auc.csv | baseline zero-shot AUC per class for every scoring method, with and without CLAHE |
| reports.csv | CheXpert Plus reports, one row per study: study, patient, findings, impression |
| report_embeddings.npz | study, report [M, 512], impression [M, 512], findings [M, 512] (zero rows where a section is missing) |
| image_report_retrieval.csv | image -> report retrieval @1/5/10: exact study match and label match, each with a random baseline |
| report_link_check.csv | share of linked reports that mention each finding, for label = 1 and label = 0 |
| class_text_embeddings.npy | [5, 512] text embedding of each evaluation class |
| normal_text_embedding.npy | [512] embedding of the "normal chest X-ray" prompts |
| class_prompts.json | prompts used for the class and normal embeddings |
| chest_kg.json / chest_kg.gpickle | knowledge graph (NetworkX MultiDiGraph) |
| kg_node_index.json | row index -> node name and type for both node embedding files |
| kg_node2vec.npy | [46, 64] Node2Vec embeddings (graph structure) |
| kg_node_medclip_text.npy | [46, 512] MedCLIP text embeddings of the nodes |
| heatmaps/ | Grad-CAM overlay (.png) and raw 224x224 map (.npy) for 10 test images |
| sample_outputs_10.json | full output of analyze_xray() for the same 10 images |
| kg_overview.png, heatmaps_overview.png | figures for the slides |
| config.json | settings and library versions of this run |

## Loading

```python
import json, pickle, numpy as np
D = "/kaggle/input/<dataset-name>"
emb = np.load(f"{D}/image_embeddings.npz", allow_pickle=True)
G = pickle.load(open(f"{D}/chest_kg.gpickle", "rb"))
nodes = json.load(open(f"{D}/kg_node_index.json"))
node_txt = np.load(f"{D}/kg_node_medclip_text.npy")
sims = node_txt @ emb["embeddings"][0]                  # all vectors are unit length
top_nodes = [nodes[i]["node"] for i in np.argsort(-sims)[:5]]
```

## Notes for Graph-RAG

- Use kg_node_medclip_text.npy to match an X-ray with KG nodes. It is in the same space as the image embeddings.
- kg_node2vec.npy only describes the graph structure. Use it, or the edges, to expand from the matched nodes. Do not compare it with image embeddings.
- Relations: indicates, co_occurs_with, differential_diagnosis, excludes, located_in. Edge attributes: relation, weight, verified, source, reference_hint. co_occurs_with and differential_diagnosis are stored in both directions.
- report_embeddings.npz is in the same space as the image embeddings, but direct image -> report similarity is weak with frozen MedCLIP (label match below random, see image_report_retrieval.csv). Use the reports as text evidence after the KG step, for example the reports that mention the predicted finding, and treat similar_reports in sample_outputs_10.json only as a weak baseline.
- report_link_check.csv shows that images and reports are joined correctly (a finding is mentioned much more often when the image has that label).
- Disease nodes use the exact CheXpert column names, so retrieved nodes can be compared with the labels (Hit@k, MRR).

## Notes for evaluation

- Test set: official CheXpert valid.csv, frontal images only. Train/val: random patients from train.csv, split by patient.
- Uncertain labels: positive for Atelectasis and Edema, negative for the others. Blank = negative.
- MedCLIP is frozen: all weights have requires_grad=False. No adapter training, no agent and no GAT in Part 1.
- Raw cosine similarity is not comparable across images (some images are less similar to every sentence), so each class is compared with the other classes (softmax5) or with normal prompts (vs_normal) on the same image.
- Images were embedded with and without CLAHE. The setting was chosen on the validation split: vs_normal, CLAHE on.
- Reports come from the Kaggle copy of CheXpert Plus (20k images). MedCLIP reads at most 77 tokens, so long findings are cut; impressions are usually short. CheXpert Plus is released by Stanford AIMI under its research-use terms.
- For F1, choose the threshold of each class on the val split and apply it to test.
- Grad-CAM explains the score of the predicted class. Check for maps that focus on the padding or on text markers.
- KG edges are not verified yet (verified=False).
- Research prototype, not for clinical use.
