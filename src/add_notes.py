"""Add simple (A2 level) English notes to the project code. Only comments and docstrings are added.

Why this file exists: the code of Parts 2 and 3 was written for speed. This helper adds
  1. a short docstring (what the function does) to every function and class, and
  2. a short comment above the important lines.
The logic of the code is never changed, so every result stays the same.
It is safe to run twice: notes that are already there are not added again.

Use:
    python src/add_notes.py src/pipeline.py          # rewrite one file in place
    from add_notes import decorate                    # or call decorate(code) on a string
"""
import ast
import sys
from pathlib import Path

# ---- 1. Docstrings: function or class name -> one or two simple sentences ----------------
DOCSTRINGS = {
    'write_json': 'Save a Python dictionary or list to a JSON file.',
    'macro_auc': ('Average AUC over the labels. AUC tells how well the scores put real positives above real '
                  'negatives (0.5 = coin flip, 1.0 = perfect). A label with only one class is skipped.'),
    'unit_rows': 'Make every row (vector) have length 1, so that a dot product is the cosine similarity.',
    'sigmoid': 'Turn any number into a value between 0 and 1.',
    'baseline_logits': ('Turn the baseline scores into logits (the numbers before the sigmoid). '
                        'The ranking of the images does not change.'),
    'ResidualAdapter': ('The only part we train. It learns a small shift for the image vector and turns the shift into '
                        'a small change of the label scores. At the start the shift is zero, so the adapter starts '
                        'exactly equal to the frozen baseline.'),
    '__init__': 'Set up the layers or the settings of this class.',
    'forward': 'Run the model once. Returns the label scores (logits); the two adapter models also return the shift.',
    'graph_scores_for_nodes': ('Score the 5 diseases from the graph: half from the disease node itself and half '
                               'from the finding nodes that support it. Strong "excludes" evidence can only lower a score.'),
    'graph_retrieve': ('Start at the graph nodes most similar to the image and walk along the edges '
                       '(at most max_hops steps). For every node keep the best path found.'),
    'conflicting': 'True if the graph says that one of the two nodes excludes the other.',
    'accept_compatible': ('Keep candidate nodes one by one (at most max_nodes), but skip a node that conflicts '
                          'with a node we already kept.'),
    'verification_state': ('Check every disease: which finding nodes support it, which contradict it, '
                           'and which predicted diseases stay "unresolved".'),
    'validation_thresholds': ('For every label choose the score cut-off that gives the best F1 on the validation set. '
                              'The test set is never used here.'),
    'agent_evidence': ('The evidence-checking agent for ONE image: retrieve evidence, check it, search again if '
                       'something is unresolved, then give every disease a gate between 0 and 1.'),
    'choose_fusion': ('Try each mixing weight on VALIDATION and keep the best one. '
                      'A weight of 0 means the graph did not help.'),
    'heatmap_for_path': 'Find the saved Grad-CAM heat-map file of this image. Returns None if there is none.',
    'explanation_payload': ('Collect everything an explanation may use: predicted labels, candidate knowledge, '
                            'unresolved checks and the warnings.'),
    'template_explanation': 'Write the explanation text from a fixed template. No language model is used.',
    'optional_llm_explanation': ('Optionally let a language model reword the text. It is OFF by default. '
                                 'If anything goes wrong, the template text is used.'),
    'diagnosis_metrics': 'Macro AUC, F1, precision and recall for one set of scores and thresholds.',
    'ranking_score': ('Retrieval score of one disease for this image. The agent adds a bonus when a finding supports '
                      'the disease and a penalty when something contradicts it.'),
    'retrieval_metrics': ('Retrieval scores over the images that have at least one target disease: '
                          'MRR, MAP and Hit@1, Hit@3, Hit@5. Images without a target disease are counted and left out.'),
    # Part 1 (notebook cells 3 to 26)
    'load_xray': 'Open one X-ray, optionally apply CLAHE, make it square and 224 x 224, and return it ready for MedCLIP.',
    'patch_transformers': 'Small fix so that the MedCLIP package works with the installed transformers version.',
    'clean_labels': ('Fix the CheXpert labels: empty = 0. An unsure label (-1) becomes 1 for Atelectasis and Edema '
                     'and 0 for the other labels.'),
    'patient_id': 'Get the patient number (for example patient00012) from an image path.',
    'pad_to_square': 'Add black borders so that the picture becomes a square. Nothing is cut off.',
    'apply_clahe': 'CLAHE makes dark and bright areas easier to see.',
    'download_weights': 'Download the MedCLIP weights (3 tries). A failed download does not delete an older copy.',
    'load_medclip': 'Load MedCLIP and freeze it, so that no weight is ever changed.',
    'unit': 'Make a vector have length 1.',
    'XrayDataset': 'Gives the X-ray images one by one to the data loader.',
    'embed_images': 'Turn many X-rays into MedCLIP vectors (embeddings), in small batches.',
    'softmax': 'Turn scores into numbers between 0 and 1 that add up to 1.',
    'auc_per_class': 'AUC of each disease. A disease with only one class in the data gives NaN.',
    'setting_name': 'Name of a setting, for example "vs_normal + CLAHE".',
    'study_key': 'Get "patient/study" from an image path, to match the image with its report.',
    'clean_text': 'Remove extra spaces. Return an empty text if the value is not text.',
    'save_overlay': 'Save a picture: the X-ray next to the same X-ray with the heat-map on top.',
    '_hook': 'Remember the output of the layer and its gradient. Grad-CAM needs both.',
    '__call__': 'Make the heat-map for one image and one text direction.',
    '__len__': 'Number of images.',
    '__getitem__': 'Return image number i.',
    'build_kg': 'Build the knowledge graph from the NODES and EDGES lists.',
    'check_kg': 'Check the graph: no unknown node, all 14 CheXpert labels present, and one connected graph.',
    'save_kg': 'Save the graph as a JSON file and as a pickle file.',
    'random_walk': 'One random walk on the graph. The numbers p and q decide how often the walk goes back or goes far.',
    'node2vec': 'Turn every graph node into a vector by learning from many random walks.',
    'nearest': 'The k nodes whose vectors are most similar to the query node.',
    # extra_experiments.py
    'n_params': 'Count the trainable numbers (parameters) of a model.',
    'predict_all': 'Run a model on all images and return probabilities between 0 and 1.',
    'test_report': 'Test macro AUC, F1, precision and recall. The thresholds come from VALIDATION only.',
    'boot_macro': 'Macro AUC on the test images in idx (used for the bootstrap).',
    # cache_loader.py
    'bounded_find': 'Look for files that match a pattern, at most max_depth folders deep.',
    # extra_retrieval_stats.py
    '_per_query': 'One row per scored test image: reciprocal rank and Hit@1, Hit@3, Hit@5, plus the patient id.',
    '_paired_summary': ('Compare the agent with the graph-only system on the same images: mean gap, patient bootstrap '
                        'range, permutation p-value and the counts of better, worse and tied images.'),
    # build_final_notebook.py
    'new_cell': 'Make one notebook cell (markdown or code) from text.',
    'text_of': 'Return the source text of cell number i of the original notebook.',
}

# ---- 2. Comments above important lines: (the line starts with ..., comment) ---------------
INLINE = [
    ('SEED = 42', 'A fixed random seed. It makes every run give the same numbers.'),
    ("DEVICE = 'cuda'", 'Use the GPU if there is one, otherwise the CPU.'),
    ('Y = np.asarray(LABELS', 'Y = true labels (0 or 1) of the 5 diseases. X = image vectors from the frozen MedCLIP.'),
    ('SPLITS = split_df', 'Find which rows belong to train, validation and test.'),
    ('assert not any(patient_sets', 'Safety check: one patient must never be in two splits (no leakage).'),
    ('adapter = ResidualAdapter(', 'Create the adapter and put the data on the device.'),
    ('optimizer = torch.optim.AdamW', 'AdamW is the optimizer. lr = learning rate = size of each step.'),
    ('for epoch in range(1, 31):', 'Train for at most 30 epochs. One epoch = one pass over all training images.'),
    ('loss = criterion(logits', 'Loss = how wrong the scores are + a small penalty for a big shift.'),
    ('optimizer.step()', 'Change the weights a little in the direction that lowers the loss.'),
    ('if value > best_adapter_auc', 'Keep the best epoch by VALIDATION AUC. The test set is never used to choose.'),
    ('if wait_epochs >= 6:', 'Stop early if validation has not improved for 6 epochs.'),
    ('NODE_SIM = unit_rows', 'Cosine similarity between every image and the text of every graph node.'),
    ('POSITIVE_RELATIONS = ', '"indicates" = strong support. "co_occurs_with" = weak support. "excludes" can only lower a score.'),
    ('GRAPH_SCORES = graph_scores_for_nodes()', 'Graph scores for all images.'),
    ('AGENT_RECORDS = [', 'Run the agent on every image and keep its full trace.'),
    ('FUSION_GRID = ', 'Mixing weights to try. 0.0 means "ignore the graph".'),
    ('GRAPH_ONLY_SCORES, graph_alpha', 'In our run validation chose weight 0.0, so the graph does not change the scores.'),
    ('VARIANTS = {', 'The 5 versions we compare. Each one adds one more part.'),
    ('bootstrap_reps = ', 'Bootstrap: draw the test PATIENTS again and again (with replacement) to see how much a number can move.'),
    ('GRAPH_RANKINGS = [', 'Rank the 12 diseases for every image (graph only).'),
    ('AGENT_RANKINGS = []', 'Same ranking, but the agent changes the score when a finding supports or contradicts a disease.'),
    ('path_index = {', 'Choose the example images from the saved sample list, not from the test results.'),
    ('assert np.array_equal(BASELINE', 'Final safety checks: the baseline was not changed and all scores are valid numbers.'),
    ('archive_path = shutil', 'Pack all result files into one zip file.'),
]


def _indent(line):
    return line[:len(line) - len(line.lstrip())]


def add_docstrings(code):
    """Insert a docstring after every def/class line that has none (names come from DOCSTRINGS)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:                       # a cell with notebook magics: leave it alone
        return code
    lines = code.split('\n')
    todo = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DOCSTRINGS and not ast.get_docstring(node) \
                and node.body[0].lineno > node.lineno:
            todo.append(node)
    for node in sorted(todo, key=lambda n: -n.body[0].lineno):
        first = node.body[0].lineno - 1
        pad = _indent(lines[first])
        lines.insert(first, f'{pad}"""{DOCSTRINGS[node.name]}"""')
    return '\n'.join(lines)


def add_inline(code):
    """Put a comment above the first line that starts with the given text (skipped if already there)."""
    lines = code.split('\n')
    for start, note in INLINE:
        for k, line in enumerate(lines):
            if line.strip().startswith(start):
                comment = _indent(line) + '# ' + note
                if k > 0 and lines[k - 1].strip() == comment.strip():
                    break                         # already added
                lines.insert(k, comment)
                break
    return '\n'.join(lines)


def decorate(code):
    """Add docstrings and inline comments to a piece of Python code. Returns the new code."""
    return add_inline(add_docstrings(code))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        path = Path(name)
        old = path.read_text()
        new = decorate(old)
        path.write_text(new)
        compile(new, str(path), 'exec')           # the file must still be valid Python
        print('notes added to', path, '| lines', len(old.split('\n')), '->', len(new.split('\n')))
