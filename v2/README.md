# Second system
Two frozen encoders (MedCLIP, RAD-DINO), small linear heads taught by labels and by report text, evidence from real reports of similar patients, and an agent that answers only when the score is clear. **Research only. Not for patients.**

![Overview](figures/fig_system_overview.png)

## Main results
- **Last step: a whole network (EVA-X) trained on NIH and CheXpert images, joined with the two-hospital model.** NIH AP images 0.786 to **0.806** (+0.019, 0.016 to 0.023), NIH all 0.823 to 0.839, Indiana 0.935 to **0.943** (+0.008, 0.004 to 0.013), CheXpert test 0.886 to 0.891 (gain not clear). At the same promise the system answers 37% of the NIH questions, before 34% (`results_notes/Results_U11_Limits_per_View.md`). This network is not part of the package yet.
- Outside test at Indiana University, 3,818 images, never used before: macro AUC **0.935** (95% interval 0.923 to 0.946), first adapter 0.921.
- CheXpert test 0.887 (first adapter 0.856). NIH test list, 25,596 images, 0.811 (0.787).
- With limits set on 3,000 local images, wrong answers at NIH fall from 9.8% to 2.4%. The price: only 30% of the questions are answered. With separate limits for AP and PA images (6,000 local images) it answers 34%, and the promise of at most 5% missed findings holds on average in both groups (`results_notes/Results_U11_Limits_per_View.md`).
- Maps taught by radiologists' boxes hit the right place in 54% (Atelectasis) and 64% (Pleural Effusion) of images, before 24% and 28%.

## What did not work
- The first retrieval gain did not survive an audit (`results_notes/Retrieval_Audit_and_PreDeclared_Plan.md`).
- The knowledge graph is still not shown to help. AP images stay weaker than PA images (0.806 against 0.854), also after the last step. The word rule for Edema was too generous; a stricter rule is now an option and does not change the results (`results_notes/Results_U10_Final_Audit.md`). The model is weaker on images with tubes and other devices.

## Folders
| Folder | Content |
|---|---|
| `cxr_agent/` | Python package with tests, model card and result tables |
| `plans/` | plans written before the tests; parts added later are marked |
| `results_notes/` | one note per step, U1 to U11, also the negative results |
| `tables/`, `figures/` | result tables and figures |
| `notebooks/` | Kaggle notebooks that make the features and train the whole networks |
| `analysis/` | analysis scripts as they were run (paths point to our working machine) |

## Not included
X-ray images, report texts, features and trained weights are not here, because they come from data with their own licences. In two notebooks and in the Indiana notebook, a packed block of such data was removed, so these cells need your own files. `python -m pytest` in `cxr_agent/` runs without private data.

`results_notes/Results_U8_Fix_Weaknesses.md` says that about 3,000 local images are needed. The later note U9 shows a rule that works with 100 to 300.
