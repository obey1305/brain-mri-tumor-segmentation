# Bundled baseline checkpoint

`baseline.pt` contains the MONAI U-Net weights selected at epoch 185 of a 200-epoch run. Input: registered pre-contrast, FLAIR and post-contrast channels; per-slice nonzero z-score normalization; 128 × 128. Output: one FLAIR-abnormality logit channel. Threshold: 0.5.

Training data: three TCGA-LGG patients from the Mateusz Buda Kaggle release, with CC BY-NC-SA 4.0 source terms; attribution is in DATASET.md. Treat these derived weights as CC BY-NC-SA 4.0 as well; no commercial permission is granted. Not clinically validated. The exact split checksum is stored in the checkpoint.
