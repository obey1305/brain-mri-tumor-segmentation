# Days 38–40 run summary

Initial training of a small MONAI U-Net, not pretrained fine-tuning. The final model is not reliable enough for medical use. Source: TCGA-LGG / Mateusz Buda; data licensing and mask meaning are documented in DATASET.md.

```json
{
  "device": "cpu",
  "epochs": 40,
  "best_epoch": 39,
  "selection": "maximum positive-validation-slice mean Dice",
  "training_slices": 36,
  "training_patients": [
    "TCGA_CS_4941_19960909",
    "TCGA_CS_4943_20000902",
    "TCGA_CS_4944_20010208"
  ],
  "validation_slices": 12,
  "validation_patients": [
    "TCGA_CS_4942_19970222"
  ],
  "test_used": false,
  "threshold": 0.5,
  "resolution": [
    128,
    128
  ],
  "seed": 38,
  "loss": "MONAI DiceCELoss sigmoid=True",
  "before_training": {
    "mean_slice_dice": 0.012246077689240504,
    "mean_slice_iou": 0.006242751944568715,
    "positive_slice_dice": 0.03673823306772151,
    "positive_slice_iou": 0.018728255833706145
  },
  "after_training": {
    "mean_slice_dice": 0.1944164781956792,
    "mean_slice_iou": 0.13921807346579604,
    "positive_slice_dice": 0.5832494345870376,
    "positive_slice_iou": 0.4176542203973881
  },
  "elapsed_seconds": 4.86,
  "positive_validation_slices": 4,
  "limitations": "Initial training from random weights, not pretrained fine-tuning. Only one validation patient; validation used for checkpoint selection, so these are development scores, not independent test estimates. Empty prediction and reference score 1; other empty overlaps score 0. Binary FLAIR abnormality, not tumor subregions."
}
```

Validation scores were used for checkpoint selection. The held-out test patient was not read or scored. See README for formulas, empty-mask policy and output paths.
