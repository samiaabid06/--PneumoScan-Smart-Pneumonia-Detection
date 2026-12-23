# Dataset

**Source:** Kermany, D., Zhang, K., Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification.* Mendeley Data. Licence: CC BY 4.0. It is also published on Kaggle as "Chest X-Ray Images (Pneumonia)".

The images are frontal chest X-rays of children aged one to five from Guangzhou Women and Children's Medical Center.

## Setup

Download the dataset and arrange it like this:

```
data/chest_xray/
├── train/NORMAL, train/PNEUMONIA
├── val/NORMAL, val/PNEUMONIA
└── test/NORMAL, test/PNEUMONIA
```

`python scripts/run_eda.py` then recalculates every statistic in `reports/eda/`.

## How the splits are used

- The published validation folder has only 16 images. It is merged with the training folder, and 15% is held out as a new validation set.
- The split is made by patient. The patient is inferred from the file name (`person12_virus_40.jpeg` belongs to `person12`), because there is no patient table.
- Four training images that closely resemble a test image are left out. On inspection they look like different patients, so this is only a precaution.
- Trained networks are scored on the test folder only by `scripts/evaluate.py`, after model selection. `scripts/run_eda.py` and `scripts/check_shortcuts.py` read it for file statistics, duplicate checks and simple non-network probes.
- Patient-level separation cannot be fully verified, because it relies on file names.
