# Agentic Graph-RAG for Explainable Chest X-ray Diagnosis

Deep Learning Principles and Practice, School of Software and Artificial Intelligence, Yunnan University.

**Live demo:** https://mamunur-ynu.github.io/chest-xray-graph-rag/ (GitHub Pages, built from [`docs/`](docs/index.html)). It has a 30-second tour, a model-facts summary, chart export as PNG, data downloads and a QR code.

A frozen medical vision-language model (MedCLIP) reads a chest X-ray, a small trained adapter improves its scores, a hand-built medical knowledge graph supplies background evidence, and a deterministic evidence-checking agent writes an explanation with its limits. Everything is evaluated on a held-out, patient-level test split.

| Part | Content | Member |
|---|---|---|
| 1 | CheXpert subset, frozen MedCLIP, CLAHE, Grad-CAM, 46-node knowledge graph, embeddings, handover export | Md Mamunur Rashid Mamun |
| 2 | Graph-RAG retrieval and agent | Md Fahim |
| 3 | Explanation, ablation, evaluation | Md Imamul Hasan |

## Headline results (test split, 202 images, patients disjoint from training)

| Measure | Frozen baseline | With adapter |
|---|---|---|
| Macro AUC | 0.743 (95% CI 0.714 to 0.773) | **0.856** (0.831 to 0.880) |
| Paired AUC gain | | +0.113 (0.081 to 0.145) |
| Macro F1 | 0.519 | 0.505 (paired difference not clear: -0.072 to 0.048) |

| Retrieval over 12 pathologies (128 scored images) | MRR | MAP | Hit@1 | Hit@3 |
|---|---|---|---|---|
| Graph retrieval | 0.319 | 0.307 | 0.078 | 0.414 |
| Agent evidence reranking | **0.388** | 0.352 | 0.172 | 0.469 |

What the measurements do **not** support:
- The graph does not improve diagnosis scores. Validation set its fusion weight to 0, so the graph supplies evidence and retrieval only.
- The adapter lowers Atelectasis AUC even though the macro AUC rises.
- All 97 graph relations are hand-built and still unverified against a source.
- Grad-CAM shows where the frozen baseline is sensitive. It is not a lesion outline and says nothing about the adapter.
- One dataset and 202 test images. Not a clinical tool.

A label-randomisation check (shuffle test labels, rerun everything) leaves every validation-chosen setting unchanged, see [`results/heldout_independence_check.json`](results/heldout_independence_check.json).

## Repository layout

```
docs/            GitHub Pages site (public build, no X-ray pixels)
web/             site template, data and build script (python web/build_site.py)
notebooks/       Chest_XRay_GraphRAG_Final_Team.ipynb (run this one); extra/ has the GPU full rerun
src/             pipeline.py, cache loader, build_final_notebook.py
results/         verified metrics, bootstrap CIs, predictions, qualitative cases
handover/        small Part 1 artefacts: knowledge graph, prompts, baseline AUCs
kaggle/          how to set up the Kaggle dataset and notebook
report/          final team report (added when finished)
```

## Reproduce

1. Verified Kaggle run: [team notebook](https://www.kaggle.com/code/fahimm2882/deep-learning) (private, ask for access). To recreate it, follow [`kaggle/README.md`](kaggle/README.md): upload the Part 1 cache as a **private** Kaggle Dataset, attach it to the notebook, Run All. CPU is enough.
2. Rebuild the site locally: `python web/build_site.py`, then open `docs/index.html`. Run `python web/tools/check_numbers.py` to confirm every number on the site matches `results/` (the deploy workflow runs this check too).

## Data and licences

Code is MIT ([LICENSE](LICENSE)). CheXpert (Stanford ML Group) and CheXpert Plus reports, MedCLIP weights and any X-ray images stay under their own terms and are **not** in this repository. The large embedding files and report text are shared only through a private Kaggle Dataset.

## Citation notes

Irvin et al., CheXpert (AAAI 2019); Wang et al., MedCLIP (EMNLP 2022); Chambon et al., CheXpert Plus (2024).
