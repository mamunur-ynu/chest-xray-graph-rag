# Kaggle setup

**Already done and verified:** private notebook `Chest X-ray Graph-RAG - Final Team Notebook` (owner `mamunurrashidmim`, shared with `fahimm2882`) attached to the private dataset `Mamun Part 1 verified cache`. Version 1 ran on CPU in 172 s without errors and reproduced baseline macro AUC 0.7433, adapter 0.8561 and retrieval MRR 0.319 to 0.388 (128 scored, 74 excluded).

https://www.kaggle.com/code/mamunurrashidmim/chest-x-ray-graph-rag-final-team-notebook

The steps below recreate it from scratch (about 10 minutes).

The notebook needs the Part 1 export (a 142 MB ZIP of embeddings, splits, graph and reports). It contains report text derived from CheXpert Plus, so keep it **private**.

## 1. Create the private dataset
1. Kaggle, **Datasets**, **New Dataset**, upload `mamunur_part1_handover (1).zip`.
2. Title: `chest-xray-part1-handover`. Visibility: **Private**.
3. **Share** the dataset with Fahim and Nafis (Contributors, view only is enough).

You can also do it from a terminal: edit `dataset-metadata.json` (put your Kaggle username in `id`), put the ZIP in a folder with that file, then `kaggle datasets create -p <folder>`.

## 2. Create the notebook
1. Kaggle, **Code**, **New Notebook**, **File, Import notebook**, choose `notebooks/deep-learning-fixed-cached.ipynb`.
2. **Add Input**, choose the dataset from step 1. Optionally also add the CheXpert dataset to show original X-ray panels.
3. Settings: Accelerator **None** (CPU is enough), Internet **Off**.
4. **Run All**. Expected check at the start: baseline macro AUC `0.7433`. Expected finish: adapter `0.856`, retrieval MRR `0.319` to `0.388`.
5. **Share**, add Fahim and Nafis as collaborators.

## 3. Which notebook is which
| File | Use |
|---|---|
| `deep-learning-fixed-cached.ipynb` | Run this first. Reuses the Part 1 export, CPU only. |
| `deep-learning-fixed-team.ipynb` | Team submission notebook: same, plus Mamun's full Part 1 code (`USE_COMPLETED_PART1=False`, needs GPU and internet). |
| `deep-learning-fixed-full.ipynb` | Everything recomputed from scratch. |

Version 14 of the old team notebook is the superseded pipeline (5-class retrieval with a trivial Hit@5 of 1.0, graph weight above zero). Replace it with the notebook above before the report is written.
