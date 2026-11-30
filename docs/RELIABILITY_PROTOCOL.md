# Reliability development protocol

Defined before new training or test scoring. This is a research prototype, not clinical validation.

- Use the publisher's full TCGA-LGG TIFF release. Verify image/mask dimensions, finite values, binary masks, duplicate file hashes and case IDs.
- Reserve 20 randomly selected previously unseen patients (seed 20261130); exclude all five historically inspected patients from this test pool. Remaining patients form development data.
- Three deterministic patient-level development folds. Each trains a fresh baseline for 10 epochs. Fixed input size 128, Adam 0.001, batch 8, seed 20261130+fold, BCE plus soft Dice. No model selection on positive slices alone.
- Each fold chooses its best epoch using all-validation-slice macro Dice, threshold 0.5. Report all folds, including poor results. Use the median best epoch count for the final development-data model (minimum 10 epochs).
- Fixed threshold 0.5. No postprocessing selected using test results. Final model trains once on development patients. Test patients are scored once after the configuration is frozen.
- Metrics at 128 × 128: slice Dice/IoU (empty-empty=1), positive-only Dice/IoU, per-patient macro Dice, negative-slice false-positive rate, false-positive pixels and positive pixels missed. Report a seeded patient-bootstrap 95% interval for patient macro Dice. These intervals cover this cohort only, not new scanners/hospitals.
- Preserve historical model and reports. Release the new model only with its measured limitations; do not claim accuracy from passing unit tests.
- Training uses all available slices with no patient overlap; duplicate content across groups is flagged and zero-information empty MRI duplicates are explicitly distinguished.

- Confirm each case ID maps to a distinct underlying TCGA participant identifier (ignore scan date for this audit). Report blank input slices separately in the final analysis so empty-empty Dice does not obscure foreground performance. Compare the historical frozen baseline on the same new test cohort as a descriptive control; do not tune either model using those results.
