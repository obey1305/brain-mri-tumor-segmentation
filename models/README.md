# Research checkpoints

- `cohort_model.pt`: new full-cohort model, 90 development patients, 10 epochs, three-fold development protocol. Higher positive overlap and more false positives on the new test cohort.
- `historical_5patient.pt`: earlier model, trained on three patients, selected on one validation patient at epoch 185/200.
- `baseline.pt`: retained historical checkpoint for old scripts/backward compatibility; app model selection uses the explicit checkpoint names above.

All use the same 47,249-parameter MONAI 2D U-Net, pre-contrast/FLAIR/post-contrast channels, per-slice nonzero z-score, 128×128 inference and sigmoid threshold 0.5. The full-cohort checkpoint contains the patient-partition checksum. See docs/RELIABILITY_REPORT.md for measured limitations; neither model is a reliable detector.

Training source: TCIA/TCGA-LGG via Mateusz Buda's Kaggle release. Dataset license: CC BY-NC-SA 4.0; these derived checkpoints are supplied under the same noncommercial/share-alike terms. No clinical validation or commercial permission is granted.
