# Brain MRI Tumor Segmentation

Project 3 · Days 31–45 · Python, PyTorch, MONAI

Objective: develop a research prototype to highlight annotated abnormality regions in brain MRI. This repository currently completes **Days 31–37**. A small randomly initialized baseline is implemented; training and the interactive application are later steps.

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

See [DATASET.md](DATASET.md) for channel order, mask meaning and limitations.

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
