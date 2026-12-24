# Results U1: whole-network training
Run 24 December 2026 (Kaggle notebook "CXR upgrade network training", version 3, 25 runs). Plan: PreDeclared_Plan_U1_U2.md.
Same 3,320 training, 977 validation and 202 test images. Learning rate and stopping epoch chosen on validation. Scores of three seeds are averaged.

| Model | Trained weights | Validation AUC | Test AUC (95% interval) | Seconds per run |
|---|---|---|---|---|
| Linear probe on frozen MedCLIP | 2,565 | 0.806 | 0.858 (0.832 to 0.883) | 2 |
| Our adapter on frozen MedCLIP | 131,712 | 0.809 | 0.858 (0.832 to 0.883) | 3 |
| MedCLIP ResNet50, last block trained | 16,015,877 | 0.813 | 0.854 (0.824 to 0.881) | 59 |
| DenseNet121 from ImageNet | 6,958,981 | 0.763 | 0.847 (0.817 to 0.875) | 151 |
| ViT-B/16 from ImageNet | 85,802,501 | 0.765 | 0.833 (0.801 to 0.862) | 409 |
| DenseNet121 from zero | 6,958,981 | 0.758 | 0.795 (0.763 to 0.826) | 304 |
| Small CNN from zero | 390,661 | 0.684 | 0.750 (0.711 to 0.786) | 114 |

- PRIMARY: best whole network by validation (MedCLIP last block) minus linear probe = -0.004 (-0.022 to 0.011). No difference shown.
- ViT-B/16 minus probe = -0.025 (-0.050 to -0.001). DenseNet121 from ImageNet minus probe = -0.011 (-0.033 to 0.011).
- Pre-training matters: DenseNet121 gets 0.847 from ImageNet and 0.795 from zero.

Limits
- MedCLIP was pre-trained with CheXpert images; the ImageNet networks were not. This helps every MedCLIP model.
- Seconds are not a fair race: whole networks ran on a GPU, the heads ran on a CPU with features computed before.
- Three seeds and three learning rates only. More data or longer tuning may help the large networks.
- DenseNet121 from ImageNet varies between seeds (single-seed mean 0.826, SD 0.026).
