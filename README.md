# Agentic Graph-RAG for Explainable Chest X-ray Diagnosis

Deep Learning Principles and Practice, School of Software and Artificial Intelligence, Yunnan University.

**Live demo:** https://mamunur-ynu.github.io/chest-xray-graph-rag/ (GitHub Pages, built from [`docs/`](docs/index.html)). Each sidebar tab opens one page with a soft transition. The pages are: an overview with a claims list, a viewer-style workbench (case series, heat-map viewport with zoom, pan, corner labels and auto-play), an evidence chat (sources with checkboxes and numbered citations; the answers are fixed templates over the retrieved evidence, no language model runs), a graph explorer you build by searching and expanding nodes, a threshold lab, a model-facts page and a limits page that includes the linear-probe, contradiction-check and graph spot-check caveats. Keyboard use: `Ctrl/Cmd+K` opens a jump palette, `←/→` or `j/k` change case, `1`-`4` switch tabs. It also has chart export as PNG, data downloads, a dark and a light theme and a QR code.

A frozen medical vision-language model (MedCLIP) reads a chest X-ray, a small trained adapter improves its scores, a hand-built medical knowledge graph supplies background information, and a deterministic evidence-checking agent writes an explanation with its limits. Everything is evaluated on a held-out, patient-level test split.

| Part | Content | Member |
|---|---|---|
| 1 | CheXpert subset, frozen MedCLIP, CLAHE, Grad-CAM, 46-node knowledge graph, embeddings, handover export | Md Mamunur Rashid Mamun (team leader) |
| 2 | Graph-RAG retrieval and agent | Md Fahim |
| 3 | Explanation, ablation, evaluation | Md Imamul Hasan |

## New: the second system (24 December 2026)

After the course presentation we audited our own results and built a second system. Everything is in [`v2/`](v2/README.md). The full report (updated 27 December 2026) is in [`report/`](report/Final_Report_public.pdf); its Section 1.5 lists what changed after the presentation.

| Macro AUC over five findings | CheXpert test (202 images) | NIH test list (25,596) | Indiana University (3,818) |
|---|---|---|---|
| Zero-shot MedCLIP | 0.743 | 0.678 | 0.764 |
| First system (adapter) | 0.856 | 0.787 | 0.921 |
| Second system, CheXpert training | **0.887** | **0.811** | 0.932 |
| Second system, two-hospital version | 0.886 | 0.823 (not an outside test) | 0.935 |
| **Last step: with a whole network (EVA-X) trained on NIH and CheXpert images** | 0.891 | 0.839 (not an outside test) | **0.943** |

**Correction.** The retrieval gain below (MRR 0.319 to 0.388) does not hold against simple controls: a fixed list that ignores the image reaches 0.386. We do not claim it any more. See the [audit](v2/results_notes/Retrieval_Audit_and_PreDeclared_Plan.md).

## First system: headline results (test split, 202 images, patients disjoint from training)

| Measure | Frozen baseline | With adapter |
|---|---|---|
| Macro AUC | 0.743 (95% CI 0.712 to 0.775) | **0.856** (0.831 to 0.880) |
| Paired AUC gain | | +0.113 (0.079 to 0.145) |
| Macro F1 | 0.519 | 0.505 (paired difference not clear: -0.070 to 0.045) |

| Retrieval over 12 pathologies (128 scored images) | MRR | MAP | Hit@1 | Hit@3 |
|---|---|---|---|---|
| Graph retrieval | 0.319 | 0.307 | 0.078 | 0.414 |
| Agent evidence reranking | **0.388** | 0.352 | 0.172 | 0.469 |
| Paired gain, 95% patient-bootstrap interval | +0.069 (0.026 to 0.113) | | +0.094 (0.031 to 0.156) | +0.055 (-0.008 to 0.117, includes 0) |

The retrieval gain is clear for MRR and Hit@1 and not for Hit@3 or Hit@5 (Hit@5: +0.008, -0.039 to 0.055). MRR was the main metric; the test was added after the first results (post hoc), no multiple-testing correction. Files: `results/retrieval_paired_stats_kaggle_v20.csv`, `results/part4b_kaggle_v20_printed.md`, code `src/extra_retrieval_stats.py`.

**Part 4c: sensitivity of the retrieval gain (Kaggle Version 23).** The agent adds a bonus b when a finding supports a disease and a penalty p when something contradicts it; b = 0.10 and p = 0.20 are fixed numbers written in the code (nothing tunes them). On a grid of b = 0 to 0.20 and p = 0 to 0.30 the MRR gain over graph-only is positive in every b > 0 setting on both the 751 validation queries (+0.061 to +0.100) and the 128 test queries (+0.041 to +0.069). The best setting on validation (b = 0.20, p = 0) gives the same test gain (+0.069) as the primary one. **The penalty never changes anything: the contradiction check flagged 0 of 977 validation and 0 of 202 test images**, so the gain comes only from the support bonus. Files: `results/part4c_sensitivity_kaggle_v23_printed.md`, code `src/extra_retrieval_sensitivity.py`.

## Part 4: is the adapter special? (team, Kaggle Version 18, CPU, 8 min 23 s; Version 19 repeats it with identical results)

Four models on the same frozen features, every setting chosen on validation, test used once (test macro AUC): linear probe **0.862** (2,565 parameters), MLP probe 0.862, zero-shot + linear residual 0.861, residual adapter 0.854 (525,312 parameters, validation-selected). Frozen baseline: 0.743.

- The adapter is clearly better than the frozen model but **not better than a linear probe** (paired patient-level bootstrap, adapter minus linear probe: -0.008, 95% interval -0.018 to +0.001; 2000 resamples). The gain comes from supervised learning on the features, not from the adapter design.
- 32-run grid (4 learning rates x 3 hidden sizes x 4 model families), long training (30, 100, 200 epochs: best epoch 24 each time), 5 seeds (std of test AUC at most 0.002), adapter ablation and calibration (Brier, ECE).
- Limits: the best learning rate of three families sits at the edge of the grid; training times were measured once on CPU; the MLP curve file is incomplete (first 19 epochs); the extra bootstraps use 2000 patient resamples (the first runs used 300, which moved the intervals only in the third decimal).
- Raw files: `results/extra_*_kaggle_v18.csv`, printed tables in `results/part4_kaggle_v18_printed.md`, code in `src/extra_experiments.py`.

What the measurements do **not** support:
- The graph does not improve diagnosis scores. Validation set its fusion weight to 0, so the graph supplies evidence and retrieval only.
- The adapter lowers Atelectasis AUC even though the macro AUC rises.
- The 97 graph relations are hand-built. A student spot-check of 23 of them against Radiopaedia and teaching pages (16 supported, 2 partly, 4 case-level only, 1 overstated) is in `results/graph_spot_check.md`; no clinician has reviewed the graph.
- Grad-CAM shows where the frozen baseline is sensitive. It is not a lesion outline and says nothing about the adapter.
- The adapter does no better than a simple linear probe on the same features (Part 4).
- One dataset and 202 test images. Not a clinical tool.

A label-randomisation check (shuffle test labels, rerun everything) leaves every validation-chosen setting unchanged, see [`results/heldout_independence_check.json`](results/heldout_independence_check.json).

## Repository layout

```
docs/            GitHub Pages site (public build, no X-ray pixels)
web/             site template, data and build script (python web/build_site.py); web/tools/add_extras.py adds the Part 4 numbers to the site data from results/
notebooks/       Team_Notebook_with_Part5.ipynb (the full notebook with outputs); Chest_XRay_GraphRAG_Final_Team.ipynb (run this one); extra/ has the GPU full rerun
src/             code (every function has a short docstring and simple comments)
                   pipeline.py              Part 2 + Part 3: adapter, graph, agent, metrics (reference copy of the notebook code)
                   cache_loader.py          loads the Part 1 files
                   extra_experiments.py     Part 4: model comparison, sweep, seeds, ablation
                   extra_retrieval_stats.py Part 4b: paired statistics for the retrieval gain
                   extra_retrieval_sensitivity.py Part 4c: how the retrieval gain depends on the two agent numbers
                   add_notes.py             adds the simple docstrings/comments (logic never changed)
                   build_final_notebook.py  builds the final Kaggle notebook from the pieces
results/         verified metrics, bootstrap CIs, predictions, qualitative cases
handover/        small Part 1 artefacts: knowledge graph, prompts, baseline AUCs
kaggle/          how to set up the Kaggle dataset and notebook
report/          final report, public copy (no X-ray images, no student numbers), and the course template
v2/              the second system: Python package, plans, results, figures, Kaggle notebooks
```

## Reproduce

1. Verified Kaggle run: [team notebook](https://www.kaggle.com/code/fahimm2882/deep-learning) (private, ask for access). To recreate it, follow [`kaggle/README.md`](kaggle/README.md): upload the Part 1 cache as a **private** Kaggle Dataset, attach it to the notebook, Run All. CPU is enough (about 8 to 9 minutes).
2. Rebuild the site locally: `python web/build_site.py`, then open `docs/index.html`. Run `python web/tools/check_numbers.py` to confirm every number on the site matches `results/` (the deploy workflow runs this check too).

3. Check the main numbers without any private data: `python check_results.py` (plain Python, no packages).

## Data and licences

Code is MIT ([LICENSE](LICENSE)). CheXpert (Stanford ML Group) and CheXpert Plus reports, MedCLIP weights and any X-ray images stay under their own terms and are **not** in this repository. The large embedding files and report text are shared only through a private Kaggle Dataset.

## Citation notes

Irvin et al., CheXpert (AAAI 2019); Wang et al., MedCLIP (EMNLP 2022); Chambon et al., CheXpert Plus (2024); Pérez-García et al., RAD-DINO (Nature Machine Intelligence 2025); Wang et al., ChestX-ray8 (CVPR 2017); Demner-Fushman et al., Open-I (JAMIA 2016).
