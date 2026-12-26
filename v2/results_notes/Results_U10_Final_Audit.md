# U10: final audit (27 December 2026)
These checks were made after all main tests. They were not planned in advance, and they change no model.

**1. Edema word rule** (`tables/audit_edema_rule.csv`). The rule also counted words such as "vascular congestion". With only the word "edema", precision at Indiana rises from 0.42 to 0.56 and recall stays 1.00. Against CheXpert labels (595 studies) both rules are equally good. In 30 of the 33 Indiana reports that still disagree, the sentence has a doubt word. The problem was found on the same Indiana reports, so this is a repair and not an outside test.

**2. Does it change the model?** (`tables/audit_edema_model_effect.csv`). The report head was taught again with the strict rule: 201 of 18,478 reports change, and the macro AUC of the final model changes by less than 0.0002 on validation, CheXpert, NIH and Indiana. The tested model is kept. The strict rule is an option in the package (`read_report(..., strict_edema=True)`).

**3. Support devices as a shortcut** (`tables/audit_support_devices.csv`). The device mark alone hardly predicts the findings (mean AUC 0.53 on the test set). The final model is weaker on images with devices: 0.864 against 0.910 (difference -0.045, -0.089 to -0.001).

**4. Thresholds of the first adapter** (`tables/audit_best_threshold_f1.csv`). With the best threshold on the test labels (a diagnosis, not a fair result), the macro F1 would be 0.692 for the adapter and 0.606 for frozen MedCLIP, against 0.505 and 0.519. The thresholds lose the F1, not the features.
