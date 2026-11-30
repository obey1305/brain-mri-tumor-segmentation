# Brain MRI FLAIR-Abnormality Segmentation

A Python, PyTorch, MONAI and Streamlit **research prototype** for segmenting manually annotated FLAIR abnormalities in registered 2D MRI sequences. It is not a clinically validated tumor detector or diagnostic application.

## Run the application

```bash
git clone https://github.com/obey1305/brain-mri-tumor-segmentation.git
cd brain-mri-tumor-segmentation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m streamlit run app.py
```

Two explicitly labeled research checkpoints are bundled: `models/cohort_model.pt` and `models/historical_5patient.pt`. The original `models/baseline.pt` is retained for older scripts. Upload a single H×W×3 TIFF with **pre-contrast, FLAIR and post-contrast MRI channels in that order**, confirm their meaning, and select Segment image. The app shows original-resolution FLAIR and predicted overlay and downloads a binary TIFF mask. Results survive reruns/downloads; new uploads clear prior predictions and modality confirmation.

Inference runs at 128×128, then interpolates probabilities to uploaded dimensions before thresholding at 0.5. This does not recover original-resolution anatomical detail or physical tumor area.

## Reliability development

The original five-patient baseline was insufficient. The revised workflow audits the full publisher dataset, reserves new test patients, uses three patient-level development folds, and reports positive masks and negative-slice false positives separately.

- [Protocol defined before new training/test scoring](docs/RELIABILITY_PROTOCOL.md)
- [Complete numerical results](RELIABILITY_RESULTS.json)
- [Human-readable evaluation](docs/RELIABILITY_REPORT.md)
- [Patient assignments](reliability_partition.json)
- [Model scope and remaining limitations](docs/MODEL_CARD.md)

These are same-source research results. Multiple folds and software tests do not establish external or clinical reliability. Empty-empty masks score Dice/IoU 1, so positive-only overlap and an all-background control are included to expose misleading averages. A false positive on a negative slice means **any** predicted foreground pixel, not a lesion-level false alarm.

## Supported inputs and rejection rules

- Single TIFF image/series; 16 MiB maximum; 32–2048 pixels per dimension.
- Three registered channels in the documented MRI order, numeric finite nonnegative intensities.
- Flat channels, malformed shapes, non-finite/negative pixels, image stacks and multiple series are rejected.
- Ordinary photographic RGB, arbitrary MRI screenshots, DICOM/NIfTI volumes and unregistered sequences are unsupported.

**Input checks cannot establish modality order, registration, scanner compatibility or clinical validity.** The user's confirmation does not replace those requirements. Segmentation probabilities are not calibrated cancer probabilities; no validated uncertainty or out-of-distribution detector is claimed.

## Reproduce cohort development

```bash
python scripts/download_full_cohort.py
python scripts/reliability_run.py
python scripts/report_reliability.py
```

The downloader retrieves the original public Kaggle archive and verifies the recorded SHA-256. By default the archive is placed in `../../work/lgg-full.zip` relative to the repository. The runner extracts only TIFF files into ignored `data/full/`, audits pairs, creates patient assignments, trains three development folds and a final model, then evaluates the new test patients once. The report script compares the frozen historical baseline on the same test group. No threshold is tuned on test results.

The test cohort is now used and must not be treated as untouched for future development. Further tuning needs another independent cohort or a clearly declared evaluation redesign. Retrying the deterministic protocol reproduces an existing evaluation, not a new independent test.

Local outputs under ignored `results/reliability/`: data audit, training histories, frozen configuration, candidate weights, per-slice development/test metrics and illustrative test comparisons. Running training does not silently overwrite the app checkpoint. Model publication is an explicit release step.

## Verification

```bash
python -m unittest discover -s tests -v
python -m pip check
```

Tests cover overlap formulas/empty masks, preprocessing and binary labels, patient isolation, architecture gradients, per-upload state, original-sized exports and input rejection. Test success verifies software contracts, not medical accuracy.

## Dataset, model and attribution

Source: [Mateusz Buda's Brain MRI segmentation release](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation), derived from TCIA/TCGA lower-grade glioma imaging. Source license: CC BY-NC-SA 4.0; derived checkpoints retain noncommercial/share-alike terms. See [DATASET.md](DATASET.md) and [model attribution](models/README.md). Raw MRI, masks and source-derived figures stay local and are excluded from Git.

The target is binary **manual FLAIR abnormality**, not separate enhancing tumor/edema subregions, a definitive cancer diagnosis, or tumor volume. Missing sequences were substituted with FLAIR in some source cases. These exported TIFFs do not retain full clinical spatial metadata.

## Project history

[Days 31–43 implementation history and historical results](docs/PROJECT_HISTORY.md). Original scripts and five-patient splits remain available for reproducibility; their older scores do not describe the full-cohort model. The historical five-patient checkpoint is retained as `models/historical_5patient.pt`.

## Current measured outcome

On the new 20-patient / 689-slice test cohort, full-cohort model Dice/IoU is **0.601/0.570**, with positive-slice Dice **0.677** and false positives on **43.5% of negative slices**. The historical model on the same group scores Dice **0.550**, positive-slice Dice **0.311**, and negative-slice FP rate **33.4%**. The larger model improves positive overlap but worsens false positives. An always-background control scores overall Dice **0.673** while detecting nothing, so aggregate Dice cannot establish reliability. Both models remain research-only and are selectable with their limitations displayed.
