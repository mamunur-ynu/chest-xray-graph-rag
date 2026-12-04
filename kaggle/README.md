# Kaggle setup

**Team notebook (all three members have access):** https://www.kaggle.com/code/fahimm2882/deep-learning
It now holds the final version: Version 25 (CPU, 657 s, no errors, all five scoreboard lines OK; Versions 23 and 24 had identical code and numbers and ran in 624 s and 797 s, so run time depends on how busy Kaggle is) is the repo notebook `notebooks/Chest_XRay_GraphRAG_Final_Team.ipynb` with simple docstrings and comments in every code cell, 2000 bootstrap resamples and the Part 4c sensitivity cell. (Before that, Version 22 failed because of a format-string mistake in one added print line, fixed in 23.) After importing the notebook into Kaggle, attach the dataset `Mamun Part 1 verified cache` again: the import resets the data sources. Earlier history: (Version 20 adds the Part 4b retrieval statistics as one extra last cell and ran on CPU in 535 s with no errors, all five scoreboard lines OK; the readable code of that cell is `src/extra_retrieval_stats.py`, and in the Kaggle copy it is stored as one compressed line because the editor breaks indentation when pasting. Before that, Version 19, CPU, 7 min 54 s, no errors, all five scoreboard lines OK, plus Part 4). Version 19 has the same code and results as Version 18 (8 min 23 s, the run shown in the report and slides); only the run-time text in the first cell was corrected to "about 8 to 9 minutes". Version 15 was a GPU run (adapter AUC 0.8552 vs 0.8561 on CPU, a tiny floating-point difference). Older versions stay in its version history. Mamun's own copy is described below.

**Already done and verified:** private notebook `Chest X-ray Graph-RAG - Final Team Notebook` (owner `mamunurrashidmim`, shared with `fahimm2882`) attached to the private dataset `Mamun Part 1 verified cache`. Version 3 ran on CPU in 208 s without errors. Its team scoreboard printed OK for baseline AUC 0.7433, adapter AUC 0.8561, graph weight 0 and retrieval MRR 0.319 to 0.388 (128 scored, 74 excluded).

https://www.kaggle.com/code/mamunurrashidmim/chest-x-ray-graph-rag-final-team-notebook

The steps below recreate it from scratch (about 10 minutes, plus an 8 to 9 minute run).

The notebook needs the Part 1 export (a 142 MB ZIP of embeddings, splits, graph and reports). It contains report text derived from CheXpert Plus, so keep it **private**.

## 1. Create the private dataset
1. Kaggle, **Datasets**, **New Dataset**, upload `mamunur_part1_handover (1).zip`.
2. Title: `chest-xray-part1-handover`. Visibility: **Private**.
3. **Share** the dataset with Fahim and Imamul (Contributors, view only is enough).

You can also do it from a terminal: edit `dataset-metadata.json` (put your Kaggle username in `id`), put the ZIP in a folder with that file, then `kaggle datasets create -p <folder>`.

## 2. Create the notebook
1. Kaggle, **Code**, **New Notebook**, **File, Import notebook**, choose `notebooks/Chest_XRay_GraphRAG_Final_Team.ipynb`.
2. **Add Input**, choose the dataset from step 1. Optionally also add the CheXpert dataset to show original X-ray panels.
3. Settings: Accelerator **None** (CPU is enough), Internet **Off**.
4. **Run All**. Expected check at the start: baseline macro AUC `0.7433`. Expected finish: adapter `0.856`, retrieval MRR `0.319` to `0.388`.
5. **Share**, add Fahim and Imamul as collaborators.

## 3. Which notebook is which
| File | Use |
|---|---|
| `notebooks/Chest_XRay_GraphRAG_Final_Team.ipynb` | **Run this one.** Part 1 (Mamun), Part 2 (Fahim), Part 3 (Imamul Hasan) and a team scoreboard. CPU only, about 3 minutes. |
| `notebooks/extra/full_rerun_gpu.ipynb` | Optional. Recomputes Part 1 from scratch (GPU and internet needed). |
| `notebooks/extra/source_team_notebook.ipynb` | Input for `src/build_final_notebook.py`. Do not run. |

Importing a notebook on Kaggle removes its inputs, so after **File, Import notebook** click **Add Input** and add `Mamun Part 1 verified cache` again.

Version 14 of the old team notebook is the superseded pipeline (5-class retrieval with a trivial Hit@5 of 1.0, graph weight above zero). Replace it with the notebook above before the report is written.
