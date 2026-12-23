# Evaluation method

This protocol was written before any candidate network was scored on the test set. The test set's file statistics and the simple probes described below were already known at that point.

## Three kinds of result

| Result | Images | Used for |
|---|---|---|
| **Original validation** | 791 unaltered images held out from the published training and validation folders | Early stopping, comparing experiments |
| **Stress validation** | The same 791 images, each with one property changed | Model selection, temperature, threshold, uncertain band |
| **Test** | The 624 images of the published test folder | Final result only, after selection |

They are always reported separately. A stress result is not a second validation set, and neither replaces the test result.

## Why plain validation is not enough

In this dataset the two classes differ in ways that have nothing to do with the lungs. A network can use such differences as a shortcut, score very well on images from the same source, and fail on others. `scripts/check_shortcuts.py` measured the following (full output in `reports/shortcuts.json`).

**File compression gives the class away, but the networks do not use it.** Most normal images in the development data were saved almost without loss. Pneumonia images and all normal test images use stronger compression. Bytes per pixel alone separate the classes with a ROC-AUC of 0.997 on validation images and 0.556 on test images. Networks never see the file, only a 224 × 224 image. Re-encoding the validation images in memory with the test set's compression table left sensitivity and specificity unchanged to within one image per class in the four networks tested.

**Exposure, framing and overall appearance do leak the class.** These linear models cannot see lung findings:

| Input to the linear model | Validation ROC-AUC | Test ROC-AUC | Validation specificity | Test specificity |
|---|---|---|---|---|
| 8 × 8 pixel thumbnail | 0.988 | 0.885 | 87% | 35% |
| Outer frame of the picture only | 0.964 | 0.816 | 83% | 27% |

**The normal test images come from a different distribution.** A linear model tells validation from test images of the same class with a ROC-AUC of 0.91 for normal and 0.64 for pneumonia images (0.5 means indistinguishable).

A near-perfect validation score therefore does not show that a network recognises pneumonia, and false alarms on normal test images should be expected.

## How the altered images are made

`pneumoscan/stress.py` applies one fixed change to each 224 × 224 greyscale validation image, in memory. Nothing is random and no original file is changed.

| Variant | Change |
|---|---|
| Darker | Gamma 1.5 |
| Brighter | Gamma 0.67 |
| Low contrast | Contrast reduced to 60% around the image mean |
| Tighter framing | 10% cropped from every side, then resized back |
| Wider shape | 10% cropped from top and bottom, then stretched back |
| Narrower shape | 10% cropped from left and right, then stretched back |
| Lower resolution | Reduced to 96 × 96, then enlarged back |

The copies show the same patients as the originals, so they are **not independent samples**. Each variant is reported on its own row with the original sample size. When the copies are pooled to compute a mean loss or to fit the decision rule, no interval or significance is claimed from the pooled count.

The altered images overlap with training augmentation, which also changes brightness, contrast, scale and position. They measure robustness to these specific changes, not to a new hospital.

## Model selection

1. Only configurations trained with at least three seeds qualify.
2. For each run, the log loss is averaged over the original images and the seven variants.
3. The configuration with the lowest mean over seeds is selected.
4. The deployed checkpoint is the seed closest to that configuration's median, not its best seed.
5. Temperature, threshold and uncertain band are fitted on the original and altered validation images.

## Confidence intervals

The intervals are 95% percentile intervals from a patient-level (cluster) bootstrap:

1. Images are grouped by the patient inferred from the file name.
2. Each round draws as many patients as there are, with replacement, and keeps all images of each drawn patient.
3. All metrics are recalculated. The threshold stays fixed.
4. After 2,000 rounds (seed 0), the 2.5th and 97.5th percentiles form the interval. Rounds that contain only one class are redrawn.

The intervals describe sampling variation within this test set. They do not cover variation between training runs, or the uncertainty of moving to another hospital.

## What cannot be verified

- **Patient-level separation.** The dataset has no patient table. Patients are inferred from file names, such as `person12` in `person12_virus_40.jpeg`. No inferred patient is shared between training and validation. Some patient numbers also occur in both the development and test data, but always with a different pneumonia type. Those pairs look no more alike than random pairs, which suggests that they are different patients but does not prove it.
- **Generalisation to other hospitals.** All images come from one centre and from children aged one to five. Without independent data from another hospital, no claim about clinical performance is justified.
