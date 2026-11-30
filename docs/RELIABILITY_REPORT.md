# Full-cohort research evaluation

The cohort and software were strengthened, but the model is **not fully reliable**. Data volume and evaluation coverage improved; the new model has a sensitivity/false-positive tradeoff rather than a uniform improvement.

## Audit and split

3,929 paired MRI slices from 110 distinct TCGA participants. No invalid image/mask pairs or exact nonconstant cross-patient duplicates were found. Previously examined five patients were excluded from the new 20-patient test pool. Ninety development patients were divided into three 30-patient validation folds; each model trained on the other 60 patients.

The protocol was defined before new training/test scoring. Three folds trained for 10 epochs. Epoch selection used all-validation-slice mean Dice. Final training used 90 development patients for 10 epochs. Fixed threshold 0.5 and no test-tuned postprocessing. The test group has now been used and cannot serve as a new untouched holdout for future tuning.

## Development folds

| Fold | Validation patients | Mean slice Dice | Positive slice Dice | Negative-slice FP rate |
|---|---:|---:|---:|---:|
| 1 | 30 | 0.677 | 0.728 | 35.1% |
| 2 | 30 | 0.697 | 0.687 | 29.8% |
| 3 | 30 | 0.693 | 0.740 | 33.1% |

Development folds were used to choose epochs; they are development results, not independent final test results.

## New test cohort: 20 patients, 689 slices

| Frozen model | Mean slice Dice | Mean slice IoU | Positive slice Dice | Negative-slice FP rate |
|---|---:|---:|---:|---:|
| Historical five-patient model | 0.550 | 0.524 | 0.311 | 33.4% |
| Full-cohort model | 0.601 | 0.570 | 0.677 | 43.5% |
| Always predict background | 0.673 | 0.673 | 0.000 | 0.0% |

New model patient-macro Dice: **0.597**, patient-bootstrap 95% interval **0.527–0.658**. The interval describes this source cohort, not external hospital/scanner performance. No formal statistical superiority claim is made.

There are 225 positive-reference slices and 464 negative-reference slices. The new model produces foreground on 202 negative slices, versus 155 for the historical model. False-positive pixels increased from 8,474 to 32,989; missed foreground pixels decreased from 74,496 to 26,085. These pixel counts are at 128×128, not native resolution or physical volume. Any foreground pixel triggers the negative-slice FP indicator; this is not a lesion-level FP rate.

**The always-background control beats both models on overall slice Dice** because empty-empty masks score 1 and negative slices dominate. It detects no abnormalities. This demonstrates why aggregate overlap alone is inadequate. The new model improves foreground overlap but has unacceptable false positives for dependable detection.

No test input in this cohort is completely constant. The nonblank mean slice Dice is 0.601.

## App changes and release decision

Both frozen research checkpoints remain selectable. The app explicitly shows their measured tradeoff; the historical default checkpoint is preserved rather than silently overwritten. Input checks reject flat channels, invalid intensities, unsupported dimensions, stacks and multiple series. Confirmation and results reset on a new upload/model selection. Results persist through downloads. Checkpoint cache keys incorporate file modification time to prevent stale model reuse after a local update.

The input validator cannot verify channel semantics, registration or distribution shift. Neither model is clinically validated. The app does not provide calibrated cancer probabilities or a validated uncertainty/OOD detector.

## Inspect and reproduce

`RELIABILITY_RESULTS.json` contains the full summaries. `reliability_partition.json` records patient assignments and the archive hash. Local `results/reliability/` contains audit, histories, frozen configuration, per-slice development/test CSVs and `test_examples.png`. The five illustrated test cases each show an annotated slice selected for visibility; they are not a representative performance sample. Raw images and masks are not included in Git.

Next research work should address class-imbalance/checkpoint objectives on development data and use an additional independent cohort for any new final evaluation. Do not tune on this now-examined test group and call it held out again. These changes establish a more honest, testable research baseline—not full reliability.
