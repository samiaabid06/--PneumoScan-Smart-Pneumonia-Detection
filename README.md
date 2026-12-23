# PneumoScan

PneumoScan classifies frontal chest X-rays as normal or pneumonia with a fine-tuned convolutional network. It reports a calibrated probability, says when it is uncertain, and shows which image regions influenced the result. The project covers the full path from raw data to a tested web application.

It is a research and education project, not a medical device.

> **Known limitation: the model partly relies on the edges of the image.** On validation images, 92.5% of its pneumonia predictions had most of the Grad-CAM heatmap in the outer frame of the picture, outside the usual lung area. A correct prediction may therefore rest on cues unrelated to disease. See [Grad-CAM explainability](#grad-cam-explainability) and [Limitations](#limitations).

![Overview page](assets/screenshots/home.png)

## Contents

[Overview](#project-overview) · [Results](#evaluation-metrics-and-results) · [Shortcut learning](#shortcut-learning-in-this-dataset) · [Installation](#installation) · [Training](#training) · [Limitations](#limitations) · [Responsible use](#responsible-use-and-medical-disclaimer)

## Project overview

| | |
|---|---|
| **Task** | Binary classification: normal or pneumonia |
| **Final model** | EfficientNet-B0, pretrained on ImageNet, fine-tuned in two stages |
| **Test sensitivity** | 97.7% (96.1 to 99.0%) |
| **Test specificity** | 82.5% (77.3 to 87.2%) |
| **Test ROC-AUC** | 0.964 (0.946 to 0.980) |
| **Main caveat** | Near-perfect validation scores do not carry over to the test set. The reasons are measured in [Shortcut learning](#shortcut-learning-in-this-dataset). |

Ranges are 95% confidence intervals.

## Problem statement

Pneumonia can appear on a chest X-ray as areas of increased opacity, and reading those images takes training. A classifier is easy to train on public data and easy to overrate: a network can score almost perfectly by learning how the images were produced instead of what they show. The harder problem is to build a classifier and find out how far its results can be trusted.

## Project objectives

- Fine-tune pretrained networks properly, and prove that the weights changed.
- Compare architectures and settings under identical conditions.
- Select a model without using the test set.
- Measure whether the model depends on dataset artefacts.
- Serve exactly the evaluated model in an application that handles errors and uncertainty openly.

## Key features

- Two-stage transfer learning with separate learning rates for backbone and head
- Data split by inferred patient, with duplicate and leakage checks
- Model selection on original and deliberately altered validation images
- Calibrated probabilities with an "uncertain" outcome
- Grad-CAM heatmaps with a warning when the evidence lies at the image edge
- Web application, JSON API, PDF summary and command-line prediction
- Dashboard that reads every result from the evaluation output and hides it if it belongs to another checkpoint

## Technology stack

| Area | Tools |
|---|---|
| Model and training | PyTorch, torchvision |
| Evaluation | scikit-learn, SciPy, NumPy, Matplotlib |
| Images | Pillow |
| Application | Flask, Waitress, HTML, CSS, JavaScript |
| PDF | ReportLab |
| Tests | pytest |

## System architecture

```mermaid
flowchart LR
  subgraph Offline
    D[(Dataset)] --> P[Preprocessing]
    P --> T[Two-stage training]
    T --> S[Model selection<br/>validation only]
    S --> C[(models/pneumoscan.pt)]
    C --> E[Test evaluation]
    E --> R[(reports/)]
  end
  subgraph Application
    U[Upload] --> V[Validation and<br/>same preprocessing]
    V --> M[Model]
    M --> G[Probability and Grad-CAM]
  end
  C --> M
  R --> B[Dashboard]
```

Training, evaluation and the application share one package, `pneumoscan/`, so preprocessing cannot drift between them.

## End-to-end workflow

| Step | Command | Output |
|---|---|---|
| 1. Analyse the data | `python scripts/run_eda.py` | `reports/eda/` |
| 2. Train | `python scripts/train.py --run ...` | `experiments/` |
| 3. Check for shortcuts | `python scripts/check_shortcuts.py` | `reports/shortcuts.json` |
| 4. Select a model | `python scripts/select_model.py` | `models/pneumoscan.pt`, `reports/selection.json` |
| 5. Evaluate once on test | `python scripts/evaluate.py` | `reports/evaluation.json`, `reports/evaluation/` |
| 6. Check the heatmaps | `python scripts/check_heatmaps.py` | `reports/heatmap_check.json` |
| 7. Serve | `python app/app.py` | http://127.0.0.1:5000 |

## Dataset

**Source:** Kermany, D., Zhang, K., Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification.* Mendeley Data, licence CC BY 4.0. It is also published on Kaggle as "Chest X-Ray Images (Pneumonia)". The images show children aged one to five from Guangzhou Women and Children's Medical Center.

| Published folder | Normal | Pneumonia |
|---|---|---|
| Training | 1,341 | 3,875 |
| Validation | 8 | 8 |
| Test | 234 | 390 |

The dataset is not included in this repository. Setup is described in [docs/DATASET.md](docs/DATASET.md).

## Preprocessing and exploratory analysis

**Split.** The published validation folder has only 16 images, so it is merged with the training folder and a new validation set is drawn by inferred patient: 4,437 training and 791 validation images. The test folder is unchanged.

**Preprocessing.** Every image is validated, converted to greyscale, resized to 224 × 224, repeated over three channels and normalised with ImageNet statistics. The same function is used everywhere.

**Augmentation.** Training images only: rotation up to 10°, shift and scale up to 10%, brightness and contrast changes. There is no horizontal flip, because it would put the heart on the wrong side.

**Findings:**

- Pneumonia makes up 74.3% of the published training images and 62.5% of the test images. The training loss is weighted to compensate.
- No file is corrupted. There are 30 groups of identical files, none of which spans two published splits or two classes.
- Four training images closely resemble a test image and are excluded from training as a precaution.

| Class distribution | Image dimensions |
|---|---|
| ![Class distribution](reports/eda/class_distribution.png) | ![Image dimensions](reports/eda/image_dimensions.png) |

## Model architecture

The final model is EfficientNet-B0 with 4,008,829 parameters. Its ImageNet classifier is replaced by dropout (0.2) and one linear layer with a single output. The network returns one logit, which temperature scaling and a sigmoid turn into a pneumonia probability.

## Transfer learning methodology

**Why transfer learning.** About 4,400 training images are too few to train a deep network from scratch reliably. A network pretrained on ImageNet already detects edges, textures and shapes, and these are useful for X-rays too.

**Weights.** torchvision's default ImageNet weights for each architecture. The small CNN is trained from scratch for comparison.

**Why the head is trained first.** The new head starts with random weights. Its first gradients are large and arbitrary, and would damage the pretrained features if the backbone were already trainable.

## Fine-tuning strategy

| | Stage 1: feature extraction | Stage 2: fine-tuning |
|---|---|---|
| **Trainable** | Head only | Head and the deepest backbone blocks |
| **Backbone learning rate** | 0 (frozen) | 0.0001 |
| **Head learning rate** | 0.001 | 0.0001 |
| **Maximum epochs** | 4 | 12 |

**Why deeper layers are unfrozen.** Early layers hold general features. Deep layers are specific to ImageNet objects, so they gain the most from adapting to X-rays.

**Why the learning rate is low.** Pretrained weights are already close to useful values. Small steps adapt them without erasing what they contain.

**How overfitting is controlled.** Frozen early layers, augmentation, dropout, weight decay, cosine learning-rate decay, and early stopping after 4 epochs without a lower validation loss. The weights with the lowest validation loss are kept.

## Frozen and unfrozen layers

Each run compares its final weights with its starting weights. For the deployed model (kept from epoch 13, stage 2):

| Block | Status | Relative weight change |
|---|---|---|
| `head` | Trained | 290.69% |
| `features.8` | Trained | 1.46% |
| `features.7` | Trained | 1.79% |
| `features.6` | Trained | 1.66% |
| `features.5` | Trained | 1.40% |
| `features.4` | Frozen | 0.00% |
| `features.3` | Frozen | 0.00% |
| `features.2` | Frozen | 0.00% |
| `features.1` | Frozen | 0.00% |
| `features.0` | Frozen | 0.00% |

Frozen blocks changed by exactly zero, including their batch-norm statistics.

## Hyperparameter experiments

All 28 runs use the same split. Each variation changes one setting of the ResNet18 reference. Results are for the original validation images.

| Experiment | Seeds | Log loss | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| `resnet18_batch16` | 1 | 0.0093 | 1.0000 | 99.7% | 100.0% |
| `resnet18_no_augment` | 1 | 0.0105 | 0.9999 | 100.0% | 99.0% |
| `resnet18_dropout_0` | 1 | 0.0148 | 0.9999 | 99.8% | 99.5% |
| `resnet18_lr_3e-4` | 1 | 0.0169 | 0.9998 | 99.8% | 99.5% |
| `resnet18_weight_decay_1e-2` | 1 | 0.0170 | 0.9999 | 99.3% | 100.0% |
| `resnet18` | 3 | 0.0175 | 0.9998 | 99.3% | 99.7% |
| `resnet18_unfreeze1` | 1 | 0.0191 | 0.9998 | 99.1% | 100.0% |
| `resnet18_no_class_weight` | 1 | 0.0194 | 0.9998 | 98.8% | 100.0% |
| `resnet50` | 3 | 0.0228 | 0.9997 | 99.4% | 99.3% |
| `resnet18_batch64` | 1 | 0.0232 | 0.9998 | 99.7% | 99.0% |
| `resnet18_dropout_0.5` | 1 | 0.0242 | 0.9998 | 99.7% | 99.5% |
| `resnet18_unfreeze4` | 1 | 0.0253 | 0.9997 | 98.8% | 100.0% |
| `resnet18_constant_lr` | 1 | 0.0266 | 0.9996 | 98.8% | 100.0% |
| `efficientnet_b0` | 3 | 0.0277 | 0.9996 | 99.4% | 99.0% |
| `resnet18_lr_3e-5` | 1 | 0.0304 | 0.9994 | 99.7% | 98.5% |
| `resnet18_sgd` | 1 | 0.0441 | 0.9986 | 99.3% | 98.5% |
| `simple_cnn` | 3 | 0.0785 | 0.9976 | 98.0% | 98.4% |
| `resnet18_baseline` | 3 | 0.1024 | 0.9939 | 97.2% | 95.1% |

- **Fine-tuning matters most.** Unfreezing two blocks lowers the log loss of ResNet18 from 0.1024 to 0.0175.
- **SGD and the lowest learning rate do worse** than the AdamW reference at these settings.
- **Most other differences are small.** Runs with one seed show a single result, and the three reference seeds alone vary by ± 0.0026. Batch size 16 and training without augmentation score best here, but with one seed each and on validation images that contain shortcuts, this is not enough to prefer them.

![Hyperparameter experiments](reports/evaluation/hyperparameters.png)

## Training configuration

| Setting | Deployed model |
|---|---|
| Optimiser | AdamW, weight decay 0.0001 |
| Schedule | Cosine decay within each stage |
| Batch size | 32 |
| Loss | Binary cross-entropy, weighted by class frequency |
| Seed | 2 |
| Epochs completed | 16 (best: 13) |
| Hardware | NVIDIA GeForce RTX 2050, mixed precision, 3.6 minutes |

![Training curves](reports/evaluation/training_curves.png)

All settings are in [configs/experiments.toml](configs/experiments.toml). Seeds are fixed, but GPU arithmetic is not fully deterministic, so repeated runs can differ slightly.

## Model comparison

Plain validation scores are too close to perfect to rank the networks. Selection therefore uses the **stressed log loss**: the mean over the original validation images and seven altered copies. Lower is better. Values are means over three seeds. The other columns describe the original validation images, with a threshold fitted to each run on those images. The deployed model uses a stricter threshold fitted on the stressed set, so its validation sensitivity below is lower.

| Configuration | Stressed log loss | Lowest ROC-AUC on any variant | Validation ROC-AUC | Accuracy | Precision | Sensitivity | Specificity | F1 | PR-AUC | Size | CPU time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`efficientnet_b0`** | 0.092 ± 0.003 | 0.992 | 0.9996 | 99.3% | 99.7% | 99.4% | 99.0% | 99.5% | 0.9999 | 16 MB | 70 ms |
| `resnet18_baseline` | 0.140 ± 0.003 | 0.989 | 0.9939 | 96.6% | 98.3% | 97.2% | 95.1% | 97.7% | 0.9978 | 45 MB | 43 ms |
| `resnet50` | 0.148 ± 0.005 | 0.993 | 0.9997 | 99.4% | 99.8% | 99.4% | 99.3% | 99.6% | 0.9999 | 94 MB | 132 ms |
| `resnet18` | 0.160 ± 0.005 | 0.993 | 0.9998 | 99.4% | 99.9% | 99.3% | 99.7% | 99.6% | 0.9999 | 45 MB | 41 ms |
| `simple_cnn` | 0.169 ± 0.011 | 0.979 | 0.9976 | 98.1% | 99.4% | 98.0% | 98.4% | 98.7% | 0.9992 | 7 MB | 2 ms |

EfficientNet-B0 has the lowest stressed log loss (0.092, next best 0.140), so it was selected. The deployed checkpoint is the seed closest to its median. By plain validation log loss, fine-tuned ResNet18 would have been chosen, although it ranks fourth of five on the stressed images. The frozen baseline ranks second under stress even though its plain validation scores are the lowest, which suggests that fine-tuning also strengthens dataset-specific cues.

![Model comparison](reports/evaluation/model_comparison.png)

## Evaluation metrics and results

| Metric | Meaning |
|---|---|
| **Sensitivity (recall)** | Share of pneumonia images that are detected |
| **Specificity** | Share of normal images that are recognised as normal |
| **Precision** | Share of pneumonia predictions that are correct |
| **F1** | Harmonic mean of precision and sensitivity |
| **ROC-AUC** | Chance that a random pneumonia image scores higher than a random normal one |
| **PR-AUC** | Area under the precision-recall curve |

### Test set

The deployed model was scored on the test set once, after selection: 624 images from about 427 inferred patients.

| Metric | Test | 95% interval | Original validation |
|---|---|---|---|
| Accuracy | 92.0% | 89.6 to 94.2% | 96.7% |
| Precision | 90.3% | 86.8 to 93.3% | 100.0% |
| Sensitivity (recall) | 97.7% | 96.1 to 99.0% | 95.6% |
| Specificity | 82.5% | 77.3 to 87.2% | 100.0% |
| F1 | 93.8% | 91.7 to 95.6% | 97.7% |
| ROC-AUC | 0.964 | 0.946 to 0.980 | 0.9997 |
| PR-AUC | 0.969 | 0.947 to 0.986 | 0.9999 |

Sensitivity holds up on the test set. Specificity falls from 100.0% to 82.5%: 41 of 234 normal images are called pneumonia. The shortcut analysis below predicted this kind of failure.

The model gives a definite answer for 87.2% of the test images, with an accuracy of 95.6% on those. Its probabilities are less reliable on test images than on validation images (expected calibration error 0.108 against 0.019).

For reference, the first version of this project, a two-layer CNN, reaches a test ROC-AUC of 0.905 with 98.5% sensitivity and 38.9% specificity at a threshold of 0.5.

The intervals come from a patient-level bootstrap: whole patients are drawn with replacement 2,000 times, with all their images, and the threshold stays fixed. The full protocol is in [docs/EVALUATION.md](docs/EVALUATION.md).

### Robustness on altered validation images

These are the same 791 validation images with one property changed. They are not new patients, and they do not replace the original validation result in the first row.

| Validation images | ROC-AUC | Sensitivity (95% interval) | Specificity (95% interval) |
|---|---|---|---|
| **Original, unaltered** | 0.9997 | 95.6% (93.6 to 97.2%) | 100.0% (100.0 to 100.0%) |
| Darker | 0.9998 | 93.9% (91.8 to 95.8%) | 100.0% (100.0 to 100.0%) |
| Brighter | 0.9996 | 97.4% (95.7 to 98.8%) | 100.0% (100.0 to 100.0%) |
| Low contrast | 0.9995 | 96.9% (95.3 to 98.3%) | 100.0% (100.0 to 100.0%) |
| Tighter framing | 0.9976 | 98.3% (97.1 to 99.3%) | 96.6% (93.8 to 99.0%) |
| Wider shape | 0.9927 | 99.3% (98.6 to 99.8%) | 77.8% (71.7 to 83.6%) |
| Narrower shape | 0.9994 | 86.9% (83.9 to 89.8%) | 100.0% (100.0 to 100.0%) |
| Lower resolution | 0.9990 | 94.7% (92.7 to 96.5%) | 100.0% (100.0 to 100.0%) |

An interval of 100.0 to 100.0% means that no error was observed. It does not mean that errors are impossible.

### Shortcut learning in this dataset

A shortcut is a feature that predicts the label in one dataset but has nothing to do with the disease. `scripts/check_shortcuts.py` found three things:

1. **File compression reveals the class, but the networks do not use it.** Most normal development images were saved almost without loss. Pneumonia images and all normal test images were not. Re-encoding validation images with the test set's compression left sensitivity and specificity essentially unchanged.
2. **Exposure and framing reveal the class.** Linear models that cannot see lung findings do well on validation images and much worse on test images:

| Input to the linear model | Validation ROC-AUC | Test ROC-AUC | Validation specificity | Test specificity |
|---|---|---|---|---|
| 8 x 8 pixel thumbnail | 0.988 | 0.885 | 87.2% | 35.0% |
| 4 x 4 pixel thumbnail | 0.947 | 0.876 | 70.9% | 46.6% |
| Outer frame of the picture | 0.964 | 0.816 | 83.3% | 27.4% |

3. **The normal test images are different.** A linear model tells validation from test images with a ROC-AUC of 0.91 for normal and 0.64 for pneumonia images, where 0.5 means indistinguishable.

![Shortcut probes](reports/shortcuts.png)

The consequence is that a high validation score on this dataset is weak evidence that a network recognises pneumonia. This applies to any model trained on it, not only to this one.

## Confusion matrix and curves

| Confusion matrix | ROC curve | Precision-recall curve |
|---|---|---|
| ![Confusion matrix](reports/evaluation/confusion_matrix.png) | ![ROC curve](reports/evaluation/roc_curve.png) | ![Precision-recall curve](reports/evaluation/pr_curve.png) |

**Error analysis.** The model makes 50 errors on the test set.

- **False positives:** 41. This is the main weakness.
- **False negatives:** 9, of which 7 are among 242 bacterial and 2 among 148 viral cases.
- **Flagged as uncertain:** 26 of the 50 errors. The other 24 are confident mistakes.

## Grad-CAM explainability

A probability alone does not show what the model reacted to. Grad-CAM weights the last convolutional feature maps by their influence on the prediction and overlays the result on the X-ray.

![Grad-CAM examples](reports/evaluation/grad_cam_examples.png)

The top row shows test images and the bottom row the overlays, including the most extreme false positive and false negative.

**For pneumonia predictions, the evidence often lies outside the lungs.** This was checked on validation images with `scripts/check_heatmaps.py`:

- In 92.5% of pneumonia predictions, more than half of the heatmap lies in the outer 10% frame of the picture. For normal predictions the share is 0.0%. The application shows a warning in these cases.
- The heatmaps reflect real behaviour. Hiding the hottest 20% of each heatmap lowers the mean pneumonia logit from 8.7 to 5.5. Hiding the coolest 20% lowers it only to 7.8.
- Hiding the outer frame changes the logit of pneumonia images by -2.6. Hiding a central area of the same size changes it by -0.4.

So the model partly relies on cues at the edge of the picture, such as arms, framing and background. This agrees with the shortcut analysis and is the most important reason not to trust the model beyond this dataset.

Grad-CAM is an inspection aid. It does not prove medical reasoning, and a plausible heatmap does not make a prediction correct.

## Application workflow

1. Upload a JPEG, PNG or WebP image. Damaged, very small and unsupported files are rejected with a reason.
2. The model returns the class, both probabilities and a heatmap.
3. If the probability falls in the uncertain band (42.4% to 96.7%), the result is shown as uncertain.
4. A PDF summary can be downloaded. Uploads are processed in memory and never written to disk.

If the checkpoint is missing or damaged, the application says so and makes no prediction.

| Prediction | Performance dashboard |
|---|---|
| ![Prediction result](assets/screenshots/result-pneumonia.png) | ![Performance dashboard](assets/screenshots/performance.png) |

| Upload | Model information |
|---|---|
| ![Upload page](assets/screenshots/upload.png) | ![Model page](assets/screenshots/model.png) |

## Project structure

```text
app/                 Web application
  app.py             Routes, API and error handling
  settings.py        Settings from environment variables
  pdf_generator.py   PDF summary
  templates/         Pages
  static/            Styles, charts and upload logic
wsgi.py              Vercel entry point
vercel.json          Vercel function settings
pyproject.toml       Runtime packages and entry point for Vercel
pneumoscan/          Reusable package
  data.py            Loading, caching and patient-grouped splitting
  preprocessing.py   Image validation and preprocessing
  model.py           Architectures and checkpoint handling
  training.py        Two-stage training and augmentation
  calibration.py     Temperature, threshold and uncertain band
  metrics.py         Metrics and patient-level intervals
  stress.py          Altered validation images
  explain.py         Grad-CAM
  inference.py       Prediction service
  paths.py           Project locations
  plotting.py        Shared figure style
scripts/             Command-line entry points
configs/             Experiment settings
experiments/         Settings, history and results of every run
reports/             Generated analysis, evaluation and figures
models/              Deployed checkpoint and the original model
tests/               Automated tests
docs/                Dataset setup and evaluation protocol
assets/screenshots/  Screenshots of the application
legacy/              Results and PDF module of the first version
data/                Dataset (not in Git)
```

## Installation

Python 3.11 or newer is required.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS and Linux
pip install -r requirements.txt
```

This is enough to run the application on a CPU. To train on an NVIDIA GPU, install the CUDA build of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Settings are optional. To change the port, device or checkpoint, copy `.env.example` to `.env`.

**Model weights** are included. `models/pneumoscan.pt` (16 MB) is the selected, fine-tuned EfficientNet-B0 that was evaluated on the test set and is used by the application, so the application works without training. Its SHA-256 is `715a82e3f286746fd0dba55df79426ef7885c82d755dda1afece41bc9d373fef`. Running `scripts/select_model.py` replaces this file. Checkpoints from the individual training runs are not stored in Git.

## Training

Set up the dataset as described in [docs/DATASET.md](docs/DATASET.md), then:

```bash
python scripts/run_eda.py
python scripts/train.py --run resnet18_baseline resnet18 efficientnet_b0 resnet50 simple_cnn --seeds 1 2 3 --skip-existing
python scripts/train.py --run resnet18_lr_3e-5 resnet18_dropout_0.5 --skip-existing
python scripts/train.py --summarise
```

`--skip-existing` keeps finished runs. Every experiment name is listed in `configs/experiments.toml`.

## Evaluation

```bash
python scripts/check_shortcuts.py
python scripts/select_model.py
python scripts/evaluate.py
python scripts/check_heatmaps.py
```

`evaluate.py` stops if an evaluation already exists, so that the test set is not used to choose between models. Add `--repeat` to reproduce the published numbers.

## Prediction and application startup

```bash
python app/app.py                                          # then open http://127.0.0.1:5000
python scripts/predict.py xray.jpeg --overlay overlay.jpg  # command line
```

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | Send an image as the form field `file` |
| `POST /api/report/<id>` | PDF summary of a recent analysis |
| `POST /api/report` | PDF summary from an image sent as `file`, for hosts that run several processes |
| `GET /api/metrics` | Evaluation results |
| `GET /api/health` | Model status and checkpoint fingerprint |

## Deployment on Vercel

The repository is prepared for Vercel, but a deployment has not been tested. `wsgi.py` exports the Flask `app`, `pyproject.toml` lists the runtime packages with the CPU build of PyTorch, and `vercel.json` leaves training and test files out of the function.

- **Size.** The function is about 950 MB uncompressed, of which PyTorch is 660 MB. This exceeds the standard 500 MB limit for Python, so the project needs Vercel's large functions beta. Set `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` in the project settings and keep Fluid compute enabled.
- **Uploads.** Vercel rejects request bodies above 4.5 MB by default. The Vercel entry point therefore limits uploads to 4 MB. The local limit stays at 16 MB.
- **PDF summaries.** Recent results are held in the memory of one process. If another instance receives the PDF request, the page sends the image again and the server repeats the analysis.

## Testing

```bash
python -m pytest
```

The 61 tests cover preprocessing, data loading and splitting, model construction, freezing and fine-tuning, checkpoints, calibration, confidence intervals, inference, Grad-CAM, invalid files, the web application, the Vercel entry point and the command line. They use synthetic images, so they run without the dataset.

## Limitations

- **One source.** All images come from young children at one hospital. Performance at other hospitals, on adults or on other equipment is unknown. Without independent hospital data, no clinical claim can be made.
- **Shortcuts.** The dataset contains cues unrelated to disease, and the model demonstrably relies on some of them. Many pneumonia predictions draw on the edge of the picture.
- **False alarms.** 17.5% of normal test images are labelled as pneumonia.
- **Patient separation cannot be fully verified.** There is no patient table. Patients are inferred from file names.
- **Two classes only.** Other lung conditions are not recognised and still receive one of the two labels.
- **Overlapping stress tests.** The altered images resemble the training augmentation. They measure robustness to those changes, not to a new hospital.

## Responsible use and medical disclaimer

PneumoScan is not a medical device and has not been clinically validated. Do not use it to diagnose, to rule out illness or to make or delay any decision about care. A qualified clinician must interpret any real X-ray. Do not upload images that identify a patient.
