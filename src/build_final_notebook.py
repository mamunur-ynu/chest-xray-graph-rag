"""Build the final team notebook (plain-English comments, clear Part 1 / 2 / 3 sections).

It only ADDS comments and text cells. The logic of every code cell is unchanged.
Run:  python src/build_final_notebook.py
"""
import json, uuid, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_notes import decorate, add_docstrings   # adds simple docstrings and comments (logic is not changed)

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'notebooks' / 'extra' / 'source_team_notebook.ipynb'
OUT = ROOT / 'notebooks' / 'Chest_XRay_GraphRAG_Final_Team.ipynb'
nb = json.loads(SRC.read_text())
cells = nb['cells']


def new_cell(kind, text):
    """Make one notebook cell (markdown or code) from text."""
    c = {'cell_type': kind, 'metadata': {}, 'id': uuid.uuid4().hex[:8],
         'source': text.splitlines(keepends=True)}
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    return c


def text_of(i):
    """Return the source text of cell number i of the original notebook."""
    return ''.join(cells[i]['source'])


# ---- Simple (A2 level) comments, added at the top of each code cell ---------
NOTES = {
    2: ["SETTINGS. You can change these 5 lines.",
        "USE_COMPLETED_PART1 = True  -> use Mamun's saved Part 1 files. Fast. No GPU needed. (Best for everyone.)",
        "USE_COMPLETED_PART1 = False -> run Part 1 again from the start. Slow. Needs GPU and internet."],
    3: ["PART 1 (fast mode): load the saved files from Mamun's Part 1.",
        "It checks that the images, the labels and the splits are in the right order.",
        "If a check fails, the notebook stops and tells you why."],
    6: ["Step 1.1: install MedCLIP and make the libraries ready.",
        "Only runs when USE_COMPLETED_PART1 is False."],
    7: ["Step 1.1: main settings for Part 1 (model type, number of patients, random seed).",
        "A seed is a fixed number. It makes the random parts give the same result every time."],
    9: ["Step 1.2: helper functions to find the CheXpert files and clean the labels.",
        "CheXpert labels: 1 = yes, 0 = no, -1 = unsure. We use fixed rules for the unsure ones.",
        "We split by PATIENT, so one patient is never in both train and test."],
    10: ["Step 1.2: make the train / validation / test table and save it."],
    12: ["Step 1.3: image helpers. Make the picture square, make it 224 x 224, and (optional) use CLAHE.",
         "CLAHE = a method that makes dark and bright areas easier to see."],
    13: ["Step 1.3: show some X-rays with and without CLAHE, so we can look at them."],
    15: ["Step 1.4: load the MedCLIP model.",
         "MedCLIP is already trained by other people. We use it as it is."],
    16: ["Step 1.4: turn images into numbers (embeddings) with MedCLIP, in small batches."],
    17: ["Step 1.4: freeze MedCLIP. Frozen means we do not change its weights.",
         "You should see 0 trainable parameters."],
    19: ["Step 1.5: baseline test with no training (zero-shot).",
         "We compare 3 scoring recipes and 2 image settings on the VALIDATION set only.",
         "The best recipe is chosen on validation. The test set is not used to choose."],
    21: ["Step 1.6: read the radiology report text and turn it into embeddings."],
    23: ["Step 1.7: Grad-CAM. It makes a heat-map of where the model is sensitive.",
         "A heat-map is NOT a drawing of the disease. It is only a hint."],
    25: ["Step 1.8: build the knowledge graph by hand.",
         "Nodes = diseases, findings (signs on the X-ray) and body parts. Edges = relations between them."],
    26: ["Step 1.8: Node2Vec. It turns each graph node into a list of numbers."],
    27: ["Step 1.8: build the graph, check it, and save it."],
    29: ["Step 1.9: analyze_xray(). One function: X-ray in, scores and heat-map out."],
    31: ["Step 1.10: save everything Part 2 needs (config, README, zip file)."],
    35: ["Step 2.1 (Md Fahim): check that the inputs are correct and keep the baseline scores unchanged."],
    37: ["Step 2.2 (Md Fahim): train a small adapter on top of the frozen features.",
         "Only TRAINING patients are used. The best epoch is chosen on VALIDATION."],
    39: ["Step 2.3 (Md Fahim): graph evidence.",
         "A relation can support a finding (+) or argue against it (-). Both are used."],
    41: ["Step 2.4 (Md Fahim): the agent checks the evidence, finds conflicts, and searches a second time if needed."],
    43: ["Step 2.5 (Md Fahim): choose the mixing weights on VALIDATION only.",
         "Result: the graph weight is 0. Validation says the graph does not improve the scores."],
    45: ["Step 2.6 (Md Fahim): write an explanation from the evidence.",
         "The text says what is known and what is only background knowledge."],
    48: ["Step 3.1 (Md Imamul Hasan): final TEST scores (AUC, F1, precision, recall).",
         "Bootstrap = resample the patients 2000 times. It gives a range (a 95% interval) for each score."],
    50: ["Step 3.2 (Md Imamul Hasan): retrieval test. Rank 12 diseases (7 are wrong choices on purpose).",
         "Scores: MRR, MAP, Hit@1, Hit@3, Hit@5."],
    52: ["Step 3.3 (Md Imamul Hasan): pick example cases BEFORE looking at the results, so we do not cherry-pick."],
    54: ["Step 3.4 (Md Imamul Hasan): save every prediction and a list of the failures."],
    56: ["Step 3.5 (Md Imamul Hasan): make the plots and the written report from the measured numbers."],
    58: ["Step 3.6 (Md Imamul Hasan): final checks and a zip file with all results."],
}

# ---- Text cells -------------------------------------------------------------
INTRO = '''# 🩻 Explainable Chest X-ray Diagnosis with Graph-RAG
**Agentic Graph-RAG for Explainable Visual-Textual Chest X-ray Diagnosis**
Deep Learning Principles and Practice · School of Software and Artificial Intelligence, Yunnan University

| Part | Who | What this part does | Main result |
|---|---|---|---|
| **1. Data and vision** | Md Mamunur Rashid Mamun | Data, frozen MedCLIP, CLAHE, Grad-CAM, knowledge graph | Baseline AUC **0.743** |
| **2. Retrieval and agent** | Md Fahim | Small adapter, graph evidence, evidence-checking agent | Adapter AUC **0.856** |
| **3. Evaluation** | Md Imamul Hasan | Ablation, uncertainty, retrieval test, explanations | Agent retrieval MRR **0.388** |

## ▶ How to run (3 steps, about 10 to 15 minutes, CPU only)
1. Check the right side of the page: the dataset **Mamun Part 1 verified cache** must be listed under *Input*.
2. Leave the settings cell as it is.
3. Click **Run All**. At the end, read the **Team scoreboard** cell.

## 🗺 Map of this notebook
`Settings` → `Part 1 (Mamun)` → `Part 2 (Md Fahim)` → `Part 3 (Md Imamul Hasan)` → `Part 4 (team: extra experiments, 4b retrieval statistics, 4c sensitivity)` → `Team scoreboard`

> ⚠ Research prototype for a course project. It is **not** a medical tool.
> What we cannot claim: the graph did not improve the scores (its weight is 0), only 23 of the 97 graph relations were checked against a source, the agent's contradiction check found nothing on our images (so its retrieval gain comes only from the support bonus), and the heat-map is a hint, not a lesion outline.
'''

SETTINGS_MD = '''## ⚙ Settings
Default = **fast mode**. It uses Mamun's saved Part 1 files, so nobody needs a GPU.
Change `USE_COMPLETED_PART1` to `False` only if you want to rebuild Part 1 from zero (GPU + internet needed).
'''

P1_MD = '''---
# 🟦 PART 1 — Data and vision (Md Mamunur Rashid Mamun)

**Goal:** prepare everything the other parts need.
**Input:** CheXpert chest X-rays, CheXpert Plus reports. **Output:** embeddings, heat-maps, knowledge graph.

| Step | What happens |
|---|---|
| 1.1 Setup | install MedCLIP, check the GPU |
| 1.2 Data | CheXpert subset, patient-level split (train / val / test) |
| 1.3 Preprocessing | resize, normalise, CLAHE |
| 1.4 MedCLIP | load the model and **freeze** it (0 trained weights) |
| 1.5 Baseline | zero-shot AUC; recipe chosen on validation |
| 1.6 Reports | report embeddings |
| 1.7 Grad-CAM | heat-maps |
| 1.8 Knowledge graph | 46 nodes, 97 relations |
| 1.9 Inference | `analyze_xray()` |
| 1.10 Export | files for Part 2 |

*In fast mode the cells of steps 1.1 to 1.10 are skipped and the saved files are loaded instead.*
'''

P1_CHECK = '''# ✅ PART 1 CHECK (Mamun): the baseline must be 0.7433.
import pandas as pd
try:
    _base = pd.read_csv(str(OUT_DIR) + "/baseline_zero_shot_auc.csv")
    print(_base.to_string(index=False))
except Exception as error:  # this check is only a helper, so it never stops the run
    print("Baseline file not found here:", error)
'''

P2_MD = '''---
# 🟩 PART 2 — Retrieval, adapter and agent (Md Fahim)

**Goal:** make the diagnosis scores better and add checked evidence.
**Input:** Part 1 files. **Output:** adapter scores, graph evidence, agent explanations.

| Step | What happens |
|---|---|
| 2.1 | check the inputs, keep the baseline unchanged |
| 2.2 | train a small adapter (training patients only, best epoch on validation) |
| 2.3 | graph evidence: relations can support (+) or oppose (-) |
| 2.4 | agent checks evidence, looks for conflicts (none found in our data), retrieves again |
| 2.5 | mixing weights chosen on validation (graph weight = 0) |
| 2.6 | write an explanation from the evidence |
'''

P3_MD = '''---
# 🟧 PART 3 — Evaluation and explanations (Md Imamul Hasan)

**Goal:** measure honestly what each part gives us.
**Input:** Part 2 scores. **Output:** tables, plots, report, zip file.

| Step | What happens |
|---|---|
| 3.1 | test scores with 95% ranges (bootstrap by patient) |
| 3.2 | retrieval test with wrong choices added on purpose |
| 3.3 | example cases picked before seeing results |
| 3.4 | every prediction and every failure saved |
| 3.5 | plots and a report made from the numbers |
| 3.6 | final checks and a zip file |
'''

P4_MD = '''---
# 🟪 PART 4 — Extra experiments (team)

**Goal:** compare our adapter with other simple models, test many settings, and check that the result is stable.
**Rule:** every setting is chosen on validation data. The test set is used only to report.
**Time:** about 10 to 15 minutes on CPU for the whole notebook (the time depends on how busy Kaggle is: Version 23 took 10 min 24 s, Version 24 took 13 min 17 s).

| Step | What happens |
|---|---|
| 4.1 | sweep: 4 model types x several sizes x 4 learning rates (validation only) |
| 4.2 | best setting of each model, one test report (AUC, F1, calibration, time) |
| 4.3 | longer training: does the adapter finish learning? |
| 4.4 | 5 random seeds: is the result stable? |
| 4.5 | adapter ablation: shift penalty and dropout |
| 4.6 | paired bootstrap by patient: is the gap between models real? |
| 4b | paired statistics: is the retrieval gain real? |
| 4c | sensitivity: does the retrieval gain depend on the two agent numbers? |
'''

SCORE_MD = '''---
# 🏁 Team scoreboard
One table for all three parts. Each line says **OK** when it matches the verified run.
'''

SCORE_CODE = '''# TEAM SCOREBOARD: read the saved result files and compare with the verified run.
import glob, json
import pandas as pd

def find_file(name):
    """Find a result file by name under /kaggle/working or the current folder."""
    for root in ("/kaggle/working", "."):
        hits = glob.glob(root + "/**/" + name, recursive=True)
        if hits:
            return hits[0]
    return None

def show(label, value, expected, tol=0.002):
    """Print OK if our number is close to the verified number, otherwise CHECK."""
    ok = abs(value - expected) <= tol
    print(("OK   " if ok else "CHECK"), label.ljust(48), f"{value:.4f}", f"(expected {expected:.4f})")

diag_path = find_file("diagnosis_metrics.csv")
result_dir = glob.os.path.dirname(diag_path)  # the Part 3 result files are all in this folder
diag = pd.read_csv(diag_path)
test = diag[(diag["split"] == "test") & (diag["class"] == "MACRO")].set_index("variant")
ret = pd.read_csv(result_dir + "/retrieval_metrics.csv").set_index("variant")
cfg = json.load(open(result_dir + "/config.json"))  # NOT the Part 1 config

print("PART 1 (Mamun): frozen MedCLIP baseline")
show("  macro AUC, baseline", test.loc["MedCLIP (selected Part 1)", "AUC"], 0.7433)
print("PART 2 (Md Fahim): adapter and graph")
show("  macro AUC, with adapter", test.loc["MedCLIP + Adapter", "AUC"], 0.8560)
show("  graph weight chosen on validation", cfg["graph_alpha"], 0.0, tol=1e-9)
print("PART 3 (Md Imamul Hasan): retrieval over 12 diseases")
show("  MRR, graph only", ret.loc["Graph", "MRR"], 0.3192)
show("  MRR, agent evidence reranking", ret.loc["Agent evidence reranking", "MRR"], 0.3879)
print()
print("Images scored:", int(ret.loc["Graph", "queries"]), "| left out (no target disease):", int(ret.loc["Graph", "excluded_no_target_positive"]))
print("Reminder: this is a course prototype, not a medical tool.")
'''

# ---- Assemble ---------------------------------------------------------------
out = []
for i, c in enumerate(cells):
    if i == 0:
        out.append(new_cell('markdown', INTRO))
        continue
    if i == 1:
        out.append(new_cell('markdown', SETTINGS_MD))
        continue
    if i == 4:
        out.append(new_cell('markdown', P1_MD))
        continue
    if i == 32:
        out.append(c)
        out.append(new_cell('code', P1_CHECK))
        continue
    if i == 33:
        out.append(new_cell('markdown', P2_MD))
        continue
    if i == 46:
        out.append(new_cell('markdown', P3_MD))
        continue
    if c['cell_type'] == 'code' and i in NOTES:
        header = ''.join('# ' + line + '\n' for line in NOTES[i])
        body = text_of(i)
        if 36 <= i <= 59:  # Part 2 and Part 3 cells: add docstrings and simple comments
            body = decorate(body)
        elif i < 36:  # Part 1 cells: add docstrings only (their comments are already good)
            body = add_docstrings(body)
        c = dict(c)
        c['source'] = (header + body).splitlines(keepends=True)
    out.append(c)
out.append(new_cell('markdown', P4_MD))
out.append(new_cell('code', (ROOT / 'src' / 'extra_experiments.py').read_text()))
out.append(new_cell('markdown', "## Part 4b: is the retrieval gain real? (paired statistics)\nSame 128 images, two systems. We compare them image by image and give a 95% range (patients are resampled, not images), a permutation test and, for Hit@k, an exact McNemar test. MRR is the one main metric; the others are descriptive."))
out.append(new_cell('code', (ROOT / 'src' / 'extra_retrieval_stats.py').read_text()))
out.append(new_cell('markdown', "## Part 4c: how sensitive is the retrieval gain to the two hand-set agent numbers?\nThe agent adds a bonus (0.1) and a penalty (0.2). They are fixed numbers written in the code; nothing in the code tunes them. Here we try a small grid of other values and show validation and test side by side. The main results do not change."))
out.append(new_cell('code', (ROOT / 'src' / 'extra_retrieval_sensitivity.py').read_text()))
out.append(new_cell('markdown', SCORE_MD))
out.append(new_cell('code', SCORE_CODE))
nb['cells'] = out
nb['metadata']['kaggle']['isInternetEnabled'] = False  # fast mode does not need internet
nb['metadata']['kaggle']['isGpuEnabled'] = False
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print('wrote', OUT, len(out), 'cells')
