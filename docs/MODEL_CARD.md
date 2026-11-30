# Model scope and intended use

This is a supervised 2D FLAIR-abnormality segmentation research prototype using the Mateusz Buda TCGA-LGG TIFF release. It is not an anatomical tumor-subregion classifier, cancer detector, diagnostic device, or clinical triage system.

## Supported input contract

One registered H×W×3 TIFF slice, with pre-contrast, FLAIR and post-contrast sequences in that order; numeric finite nonnegative intensities; 32–2048 pixels per dimension; nonconstant channels. The user must confirm sequence semantics. No image-only validator can establish correct modality labels or registration. Ordinary RGB photographs, arbitrary screenshots, Z/time stacks and DICOM/NIfTI volumes are not accepted by this app.

Inference resizes to 128×128. It then interpolates probabilities to original dimensions before applying the fixed 0.5 threshold. Original-sized output is not evidence of original-resolution accuracy. Scores in the reports are calculated at 128×128 against nearest-neighbor resized annotations.

## Evaluation boundaries

The full source has 110 patients. A new seeded 20-patient test group excludes all five historically examined cases. Three development folds operate only on the remaining 90 patients. Test results are not used to tune thresholds or preprocessing. All metrics and weaker folds must be reported; no reliability claim is inferred from the best fold.

Empty-reference slices matter: empty-empty Dice is 1, so an all-background model can achieve superficially favorable aggregate scores. Positive-reference Dice and negative-slice false-positive rate are therefore reported together, along with an all-background control. Patient-level bootstrap intervals quantify variation within this dataset only.

## Remaining failure modes

Small regions, ambiguous boundaries, scanner/site differences, missing or substituted sequences, modality-order errors, intensity-distribution shift, and 2D loss of through-plane context can all produce incorrect masks. Segmentation probability is not a calibrated probability of cancer. There is no validated uncertainty or out-of-distribution detector, and no clinically justified sensitivity/specificity claim.

Additional external cases, expert review, prospective testing and context-specific requirements would be necessary before any medical use. Keep results labeled as predictions and review every case.

## Licensing

Source attribution and CC BY-NC-SA 4.0 dataset terms are documented in DATASET.md. Derived checkpoints are supplied under the same noncommercial/share-alike terms; no source MRI or annotation imagery is redistributed in the repository.
