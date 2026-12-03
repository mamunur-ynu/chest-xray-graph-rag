# Graph spot-check (web sources, not a clinical review)

Checked 23 of the 97 relations on 2026-12-04 against Radiopaedia and a few teaching pages. This is a student spot-check, not expert validation: the graph stays marked as unverified, and the retrieval gain must not be read as clinical validity.

Result: 16 supported, 2 partly supported, 1 overstated, 4 case-level only.

| Source | Relation | Target | Verdict | Note | Link |
|---|---|---|---|---|---|
| Kerley B lines | indicates | Edema | supported | Radiopaedia septal-lines article / radiologymasterclass: specific for interstitial edema in suspected LV failure; also seen in lymphangitis, sarcoidosis (so not exclusive) | https://radiopaedia.org/articles/1552 |
| Kerley B lines | located_in | Lung periphery | supported | Thin 1-2 cm lines at the lung periphery, perpendicular to the pleura | https://radiopaedia.org/articles/1552 |
| Kerley B lines | located_in | Lung base | supported | Usually seen at the lung bases | https://radiopaedia.org/articles/1552 |
| Deep sulcus sign | indicates | Pneumothorax | supported | Sign of pneumothorax on supine film (not on upright film) | https://www.radiopaedia.org/articles/deep-sulcus-sign |
| Deep sulcus sign | located_in | Costophrenic angle | supported | Abnormally deep costophrenic angle | https://www.radiopaedia.org/articles/deep-sulcus-sign |
| Air bronchogram | indicates | Consolidation | supported | More common in consolidation than collapse; also seen in alveolar edema (non-specific) | https://radiopaedia.org/articles/air_bronchogram |
| Air bronchogram | located_in | Bronchi | supported | Gas-filled bronchi against opacified lung | https://radiopaedia.org/articles/air_bronchogram |
| Silhouette sign | indicates | Consolidation | supported | Loss of a normal border localizes airspace opacity | https://radiopaedia.org/articles/29979 |
| Silhouette sign | indicates | Atelectasis | supported | Same article: airspace opacity, atelectasis or mass | https://radiopaedia.org/articles/29979 |
| Volume loss | indicates | Atelectasis | supported | Generic marker of lobar collapse | https://radiopaedia.org/articles/8311 |
| Mediastinal shift | indicates | Atelectasis | supported | Shift toward the side of collapse (opposite direction with a large effusion) | https://radiopaedia.org/articles/19437 |
| Elevated hemidiaphragm | indicates | Atelectasis | supported | Non-specific sign of lobar collapse | https://radiopaedia.org/articles/left-lower-lobe-collapse |
| Blunted costophrenic angle | indicates | Pleural Effusion | partly supported | Usually a small effusion, but far from pathognomonic (pleural thickening, scarring, atelectasis, emphysema) | https://radiopaedia.org/articles/blunting-of-the-costophrenic-angle |
| Blunted costophrenic angle | located_in | Costophrenic angle | supported | By definition | https://radiopaedia.org/articles/blunting-of-the-costophrenic-angle |
| Meniscus sign | indicates | Pleural Effusion | supported | Meniscus-shaped contour of a free effusion on the frontal view | https://radiopaedia.org/articles/pleural-effusion |
| Meniscus sign | located_in | Lung base | partly supported | Described along the lateral chest wall in the dependent part, not strictly the lung base | https://radiopaedia.org/articles/pleural-effusion |
| Pleural Effusion | located_in | Costophrenic angle | supported | Fluid first collects in the dependent costophrenic sulci | https://radiopaedia.org/articles/pleural-effusion |
| Consolidation | indicates | Pneumonia | overstated | Consolidation is not only infection; the edge should be differential_diagnosis, not indicates | https://www.radiologymasterclass.co.uk/gallery/chest/pulmonary-disease/air_bronchogram |
| Consolidation | co_occurs_with | Atelectasis | supported | Collapse and consolidation frequently coexist (emergency CXR review) | https://storage.imrpress.com/IMR/hmed/application/10.12968/hmed.2005.66.sup1.18525.pdf |
| Edema | co_occurs_with | Pleural Effusion | case-level only | Radiopaedia edema cases show small effusions; no frequency source checked | https://radiopaedia.org/cases/98342 |
| Edema | co_occurs_with | Cardiomegaly | case-level only | Radiopaedia cases show enlarged heart with edema; one case has normal heart size with edema | https://radiopaedia.org/cases/98342 |
| Cardiomegaly | co_occurs_with | Edema | case-level only | Same as above | https://radiopaedia.org/cases/98342 |
| Pleural Effusion | co_occurs_with | Cardiomegaly | case-level only | Same cases; no frequency source checked | https://radiopaedia.org/cases/15434 |

Not checked (about 74 relations): the 12 'No Finding excludes ...' edges (a CheXpert labelling convention, not a medical claim), most located_in edges for generic anatomy, and signs such as peribronchial cuffing, upper-lobe vascular redistribution, visceral pleural line, cortical break, pleural thickening, ground-glass opacity, nodule and mass.
