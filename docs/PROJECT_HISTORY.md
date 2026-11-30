# Brain MRI Tumor Segmentation

Project 3 · Days 31–45 · Python, PyTorch, MONAI

Objective: develop a research prototype to highlight annotated abnormality regions in brain MRI. This repository currently completes **Days 31–43**. A small baseline has been trained on the development subset; the interactive application is a later step.

## Day 31 — repository and environment

Python 3.11 isolated environment with PyTorch, MONAI, NumPy, Matplotlib, nibabel and tifffile. Exact installed dependencies are saved in `requirements-lock.txt`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
```

Verified imports and a small MONAI 2D UNet forward pass with three input channels and one output channel. This smoke check uses random weights and is not a trained tumor model.

## Day 32 — small annotated MRI subset

```bash
python scripts/download_data.py
```

Downloads 12 axial image/mask pairs (slices 10–21 from one case) from Mateusz Buda's [Brain MRI segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation). This is a deliberately small **inspection subset**, not the full 110-patient dataset. Download URLs, sizes and SHA-256 hashes are written to `data/manifest.json`. The script requires `curl` and internet access. The publisher's current-file endpoint is used, so hashes document this download snapshot rather than guaranteeing future source immutability.

Data are stored locally under `data/raw/` and excluded from Git. Dataset metadata identifies the license as **CC BY-NC-SA 4.0**; retain the source attribution and review its conditions before redistribution or other use. Source images originated in TCIA's TCGA lower-grade glioma collection.

## Day 33 — inspect MRI and mask representation

```bash
python scripts/inspect_data.py
```

Checks every pair's shape and pixel values, saves a machine-readable inspection report, and creates `results/mri_mask_inspection.png` with FLAIR MRI, manual annotation and overlay for three slices. Reports and figures remain local under `results/`.

See [DATASET.md](../DATASET.md) for channel order, mask meaning and limitations.

## Planned later deliverables

- Train or adapt a brain MRI segmentation model.
- Visualize predicted tumor/abnormality masks.
- Evaluate Dice/IoU and compare predictions with expert annotations.
- Build an interactive application.
- Record a demonstration and document reproducible use.

The original one-patient inspection subset was expanded in Days 34–37 to enable patient-level splitting. These materials are for learning and research; no diagnostic performance has been established.

## Days 34–37 — preprocessing, patient splits and baseline

```bash
python scripts/download_data.py   # original patient
python scripts/expand_subset.py   # four additional patients
python scripts/prepare_day34_37.py
python -m unittest discover -s tests -v
```

The expanded subset includes 12 slice/mask pairs from each of five patients. It is still a small development example, not the complete dataset. The pinned source paths for the added patients are in `subset_files.json`; the local download manifest records SHA-256 values.

- **Day 34:** visualize five slices, one from each patient, with manual masks. For inspection, the most annotated downloaded slice from each patient is chosen; every downloaded slice remains in the split manifest. Figure: `results/day34_37/five_mri_slices.png`.
- **Day 35:** normalize each MRI sequence using its own nonzero pixels (z-score), preserve zero background, convert masks to binary float32, resize images with bilinear interpolation and masks with nearest-neighbor interpolation. Default output is 128 × 128. Outputs are channel-first PyTorch tensors, with original modality order preserved. No validation/test cohort statistics are fitted.
- **Day 36:** seeded patient-level split, approximately 60/20/20 (three training patients, one validation patient, one test patient). `splits.json` records every image/mask path and patient assignment. All slices from a patient stay in one group.
- **Day 37:** small MONAI 2D U-Net with channels 16/32/64, three input modalities and one output logit channel. `build_model()` creates random weights. Apply sigmoid for probabilities; a threshold and performance evaluation belong to later work.

`mri/pipeline.py` supplies preprocessing, split construction, `MRISliceDataset`, and the baseline architecture. The preparation script loads a real training batch and checks a forward/backward pass. The smoke loss is a software check, not model accuracy. No optimizer training, validation scoring, or test scoring has been performed.

Mask foreground represents manual FLAIR abnormality, not separate tumor subregions. Splitting by patient prevents slice leakage, but one validation and one test patient are insufficient for robust performance estimates. Enlarge the cohort before meaningful evaluation.

Verified current split: training **36 slices / 3 patients**, validation **12 slices / 1 patient**, testing **12 slices / 1 patient**. Baseline size: **47,249 trainable parameters**. All 60 image/mask pairs preprocess successfully; five automated tests pass.

## Days 38–40 — inference, baseline training and validation metrics

```bash
python scripts/train_day38_40.py --epochs 40
python -m unittest discover -s tests -v
```

The script trains the small U-Net from **random initialization**; this is initial training rather than fine-tuning pretrained weights. It uses only the 36 training slices from three patients, Adam (learning rate 0.001), batch size 4, seed 38, CPU and MONAI DiceCELoss. Inputs and binary reference masks are 128 × 128; sigmoid probabilities are thresholded at 0.5. The checkpoint with greatest mean Dice on the four positive validation slices is selected. No test image is loaded for training, selection, visualization or scoring.

- **Day 38:** five evenly spaced slices in numerical order from the validation patient are inferred and visualized, with manual masks and both untrained/trained predictions.
- **Day 39:** 40 epochs completed; checkpoint selected at epoch 39. No pretrained fine-tuning is claimed.
- **Day 40:** Dice and IoU calculated separately for all 12 validation slices, with aggregate and positive-only summaries.

| Validation subset | Mean slice Dice | Mean slice IoU |
|---|---:|---:|
| All 12 slices | 0.1944 | 0.1392 |
| Four positive-reference slices | 0.5832 | 0.4177 |

**The model remains unreliable on empty masks.** All eight negative validation slices contain false-positive predictions and score zero. Positive-only scores must not be presented as overall accuracy. Validation comes from only one patient and is used for checkpoint selection; these are development scores, not independent generalization estimates. Metrics describe resized 2D FLAIR-abnormality masks, not physical tumor volume or individual tumor subregions.

Dice = 2 × intersection / (predicted pixels + reference pixels). IoU = intersection / union. An empty prediction paired with an empty reference scores 1; one empty mask with nonempty counterpart scores 0. Macro averages weight slices equally.

Local outputs under `results/day38_40/` (excluded from Git):
- `best_baseline.pt`: model state, epoch, seed, input size, threshold and split-file checksum.
- `five_predictions.png`: comparison for five validation images.
- `prediction_1.npy` through `prediction_5.npy`: binary predictions shown in the figure.
- `validation_metrics.csv`: per-slice counts, Dice and IoU.
- `training_history.csv`: epoch losses and validation metrics.
- `training_summary.json`: configuration, before/after scores and limitations.

The metric unit tests cover hand-calculated overlap, empty/disjoint masks and invalid input. The existing preprocessing, patient-split, and architecture tests remain passing.

## Days 41–43 — comparison, errors and interface

Run `python scripts/analyze_day41_42.py` for a 12-slice comparison against the manual validation annotations. Green marks overlap, red false positives, blue missed foreground. Local outputs: `results/day41_42/error_comparison.png`, `error_metrics.csv`, `summary.json`.

The baseline produces 11,434 false-positive pixels and 60 false-negative pixels at 128 × 128 across the validation images. All eight negative slices have false positives. Visual comparison shows scattered background/edge predictions and spurious regions in negative slices. These observations establish failure patterns, not their biological cause. The tiny three-patient training cohort, random initialization and short training are plausible contributors, not proven causal explanations. Further work should assess negative-slice sampling, background handling and independent validation before claiming improvement. The test patient remains unused.

Start the Day 43 interface with `python -m streamlit run app.py`. Upload a single H × W × 3 TIFF containing registered pre-contrast/FLAIR/post-contrast channels, confirm modality order, and click Segment image. The app shows FLAIR and predicted overlay and downloads a binary TIFF mask. The current checkpoint is bundled in `models/baseline.pt`. Inputs are limited to 16 MiB and 2048 × 2048; volumes, arbitrary screenshots and photographic RGB are unsupported. Shape checks cannot verify channel semantics, hence the confirmation. Predictions remain at 128 × 128 and are not clinically validated.

## Reliability fixes (current model)

Historical Day 38–43 scores above describe the original 40-epoch model. The app now loads `models/baseline.pt`, bundled with the repository, so a fresh clone does not require training. The replacement was trained for 200 epochs with the same patient split; checkpoint selection uses mean Dice across **all** validation slices, including negatives (best epoch 185). Threshold remains 0.5. Validation Dice/IoU improved to 0.6752/0.6418; these are development scores. `MODEL_RESULTS.json` records current validation and one-time frozen-model test results. The test patient has now been evaluated and is no longer an untouched future holdout. No tuning was performed using its results.

App results persist in session state across reruns and downloads, and a new upload clears old results. Probabilities are resized back to original input dimensions before thresholding and TIFF export. This preserves dimensions, not lost anatomical detail: inference still operates at 128 × 128. Compatible registered MRI sequences remain mandatory; arbitrary images are not supported.

Ten tests cover the pipeline, metrics, result persistence and original-resolution export. The dataset remains only five patients; stronger evidence requires additional independently sampled patients. This fix improves software and the development baseline, not clinical validity. Model weights derive from the noncommercial dataset; see `models/README.md` before reuse.
