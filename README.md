# HAM10000 Skin Lesion Classification

A deep learning pipeline for classifying dermatoscopic skin lesion images into 7 diagnostic categories, using a transfer-learning ResNet50 with a lesion-level data split, class-imbalance-aware training, hyperparameter search via Optuna, and full experiment/data versioning via MLflow and DVC.

[![Python](https://img.shields.io/badge/python-3.13-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-red.svg)]()
[![DVC](https://img.shields.io/badge/DVC-tracked-945DD6.svg)]()
[![MLflow](https://img.shields.io/badge/MLflow-tracked-0194E2.svg)]()

## Table of Contents
- [Problem Definition](#problem-definition)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Approach](#approach)
- [Splitting Strategy](#splitting-strategy-lesion-level-not-image-level)
- [Handling Class Imbalance](#handling-class-imbalance)
- [Hyperparameter Search (Optuna)](#hyperparameter-search-optuna)
- [Results](#results)
- [Experiment & Data Versioning](#experiment--data-versioning)
- [Known Limitations](#known-limitations--open-problems)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [References](#references)

---

## Problem Definition

Skin cancer is among the most common cancers worldwide, and early, accurate diagnosis materially affects patient outcomes — particularly for melanoma, where late detection is strongly associated with worse prognosis. Dermatoscopic imaging is a standard, non-invasive tool used by dermatologists, but expert interpretation is time-intensive and access to specialists is uneven, especially in low-resource settings.

This project frames skin lesion diagnosis as a **7-class image classification problem**: given a dermatoscopic image, predict which diagnostic category the lesion belongs to. The aim is a technically sound, honestly evaluated classification pipeline that confronts the dataset's real difficulties — severe class imbalance, duplicate-lesion leakage risk, and the outsized clinical cost of missing melanoma specifically — rather than optimizing a single headline accuracy number.

**This is a research/educational exercise, not a clinical tool.** No model at this stage of development or validation should be used for actual diagnostic decisions — a point echoed again in Limitations below, deliberately, since it matters enough to say twice.

---

## Dataset

**HAM10000** ("Human Against Machine with 10000 training images") is a collection of dermatoscopic images of pigmented skin lesions, released as a benchmark dataset for automated skin cancer classification research by Tschandl et al. (2018) — see [References](#references).

- **10,015 images** across **7,470 unique lesions**
- Each lesion may have **multiple images** (1,956 lesions have more than one photo — same lesion, different angle/zoom/session)
- **7 diagnostic classes** (`dx` column):

| Code    | Diagnosis                                     |
|---------|-----------------------------------------------|
| akiec   | Actinic keratoses / intraepithelial carcinoma |
| bcc     | Basal cell carcinoma                          |
| bkl     | Benign keratosis-like lesions                 |
| df      | Dermatofibroma                                |
| mel     | Melanoma                                      |
| nv      | Melanocytic nevi                              |
| vasc    | Vascular lesions                              |

- Images are provided as `.jpg` files across two folders (`HAM10000_images_part_1`, `HAM10000_images_part_2`), with metadata (diagnosis, patient age/sex, lesion location, lesion ID) in a separate CSV.
- **No official train/val/test split is provided** — this was constructed manually as part of this project (see [Splitting Strategy](#splitting-strategy-lesion-level-not-image-level)).
- Dataset source: [Kaggle mirror](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) / [ISIC Archive](https://www.isic-archive.com/).

---

## Exploratory Data Analysis

The ultimate goal of Exploratory Data Analysis (EDA) is understanding the dataset completely. Full EDA was performed in `notebooks/01_eda.ipynb` (not committed — see [Project Structure](#project-structure)). Key findings are reproduced here with exported plots.

### Class Distribution

`nv` accounts for the large majority of images, while `df` and `vasc` together make up a small fraction of the dataset. This severe imbalance directly motivated the class-weighted loss function used during training (see [Handling Class Imbalance](#handling-class-imbalance)).

![Class distribution](reports/figures/class_distribution.png)

### Sample Images per Class

Representative examples from each diagnostic category.
Notable: some classes (`mel` vs `nv`, `bkl` vs `mel`) show real visual similarity even to the eye, foreshadowing where the trained model is later most likely to confuse predictions (see Confusion Matrix in Results).

![Sample grid](reports/figures/sample_images_per_class.png)

### Patient Metadata

Age, sex, and lesion localization distributions. These fields were not used as model inputs — the model classifies from image data alone — but provide useful context on dataset composition.

![Metadata distributions](reports/figures/metadata_distributions.png)

### Augmentation Examples

Confirms the augmentation pipeline (flips, rotation, shift/scale/rotate jitter) preserves the diagnostic lesion region rather than destroying it. Skin lesions have no inherent orientation, so augmented versions correctly look like plausible photographs of the same lesion rather than dramatically different images — that similarity is expected, not a flaw. Some augmented crops show minor black corner padding from rotation, a known artifact of this augmentation type.

![Augmentation examples](reports/figures/augmentation_examples.png)

### Brightness Distribution per Class

Mean pixel brightness per class, checking for systematic lighting/acquisition differences that could confound the model. `mel` shows the widest spread and lowest median brightness among all classes.

![Brightness distribution](reports/figures/brightness_per_class.png)


## Approach

**Model:** ResNet50 pretrained on ImageNet, with the backbone mostly frozen and only the last 2 residual blocks plus the final classification layer fine-tuned. This transfer-learning setup is appropriate for a mid-sized medical imaging dataset: training a CNN from scratch on ~10k images would be far more prone to overfitting, while fully fine-tuning the entire backbone would be slower and risk overfitting the earlier, more general-purpose convolutional filters, without a clear accuracy benefit at this dataset size.

> A multi-backbone comparison (e.g. ResNet18, MobileNetV2) was considered but not implemented — the current codebase supports ResNet50 only. Extending `model.py` to support architecture selection via config is a natural next step, noted under [Known Limitations](#known-limitations--open-problems).

**Input pipeline:** Images are resized to 224×224 (matching ResNet50's ImageNet pretraining resolution) and normalized using ImageNet channel statistics. Training images undergo augmentation (see EDA above); validation and test images are only resized and normalized, so evaluation reflects real, unaltered inputs.

**Training:** Adam optimizer, class-weighted cross-entropy loss, early stopping on validation loss (patience-based), and checkpointing of the best model by validation loss rather than accuracy.
Experiment tracking via MLflow; hyperparameter search via Optuna; data and model versioning via DVC.

**Why validation loss, not accuracy, for checkpoint selection?** Loss captures prediction confidence, not just correctness, and is more sensitive to the onset of overfitting. Since the loss is class-weighted, selecting on it also implicitly favors models that perform well on minority classes (`mel`, `df`, `vasc`), not just on the majority class — a later epoch sometimes shows marginally higher accuracy but worse (higher) loss, and loss is treated as the more reliable signal.

---

## Splitting Strategy: Lesion-Level, Not Image-Level

This is the most important design decision in the pipeline, and the one most likely to be overlooked.

Because many lesions have multiple images, a naive random split (or an `sklearn` split applied directly to the list of images) can place different photos of the **same lesion** into both the training and test sets. Since images of the same lesion are frequently near-duplicates, this leaks information across the split boundary — the model can partly "recognize" a lesion it already saw in training, rather than genuinely generalizing to a new one. The result is validation/test metrics that look better than the model actually deserves.

To avoid this, the dataset is split at the **lesion level**: all images belonging to a given `lesion_id` are kept entirely within one split (train, validation, or test), never divided across splits. The split is also stratified by diagnosis so that class proportions stay reasonably consistent across train/val/test.

Resulting split (roughly 70/15/15 by image count):

| Split | Images      |
|-------|--------     |
| Train | 7,018       |
| Validation | 1,507  |
| Test | 1,490        |

---

## Handling Class Imbalance

HAM10000 is significantly imbalanced. `nv` makes up roughly two-thirds of the dataset, while classes like `df` and `vasc` each represent under 2%. A model can reach deceptively high raw accuracy by simply predicting the majority class most of the time — non-informative, and in a medical context, exactly the failure mode you don't want.

To address this:

- **Weighted loss function** — class weights computed via inverse frequency from the training set's label distribution, passed into cross-entropy loss, penalizing misclassification of underrepresented classes more heavily.
- **Stratified lesion-level splitting** (above) — keeps class proportions consistent across train/val/test.
- **Evaluation beyond raw accuracy** — per-class recall, precision, F1, and a normalized confusion matrix (see [Results](#results)).

---

## Hyperparameter Search (Optuna)

Rather than hand-picking learning rate and batch size, a bounded hyperparameter search was run using **Optuna**, searching:

- **Learning rate**: log-uniform between `1e-5` and `1e-2`
- **Batch size**: categorical over `{8, 16, 32}`

Each trial trained for a capped budget (12 epochs) with **median pruning** (`MedianPruner`, 3-epoch warmup) — trials performing worse than the median of other trials at the same epoch were stopped early, making a 20-trial search computationally feasible. The search used persistent SQLite storage (`optuna_study.db`), allowing it to be safely resumed after an interruption (this project's search was in fact resumed once, after a hardware interruption mid-run).

**Best trial found:**

| Hyperparameter | Value |
|---|---|
| Learning rate | 0.00018 |
| Batch size | 8 |
| Validation loss (capped 12-epoch trial) | 0.5046 |

These hyperparameters were used for a full, uncapped final training run (see Results), which achieved a very similar validation loss (0.5010) to the capped trial — indicating the found hyperparameters generalize and the result wasn't a fluke of the shorter trial budget.

All trials are logged as nested MLflow runs under `HAM10000_Optuna_Search`, viewable via `mlflow ui`.

---

## Results

| Architecture | Val Acc | Test Acc | Balanced Acc (macro recall) | Macro F1 | Best Epoch (early stop) |
|---|---|---|---|---|---|
| ResNet50 (this project) | 83.81% | 82.35% | 72.8% | 0.700 | 12 (stopped @ 17) |


### Training Curves

![Training curves](reports/figures/training_curves.png)

### Confusion Matrix (Test Set, Row-Normalized)

Raw counts are misleading given the severe imbalance (`nv` has 1,001 test images vs. `df`'s 21) — normalizing each row to percent-of-true-class makes per-class performance directly comparable.

![Confusion matrix](reports/figures/confusion_matrix_normalized.png)

### Per-Class Metrics

| Class | Precision | Recall | F1 | Test support |
|-------|-----------|--------|-----|---------------|
| akiec | 0.440 | 0.733 | 0.550 | 45 |
| bcc   | 0.703 | 0.693 | 0.698 | 75 |
| bkl   | 0.616 | 0.646 | 0.631 | 164 |
| df    | 0.577 | 0.714 | 0.638 | 21 |
| mel   | 0.615 | 0.604 | 0.610 | 159 |
| nv    | 0.938 | 0.904 | 0.921 | 1001 |
| vasc  | 0.909 | 0.800 | 0.851 | 25 |

**The most clinically significant number in this table is melanoma (`mel`) recall: 60.4%.** Of true melanoma cases, 20.8% were misclassified specifically as `nv` — the worst-case failure mode for this task, representing a missed cancer rather than a false alarm. This confusion is visually consistent with the sample-image observation above (`mel`/`nv` visual similarity) and is a recognized hard sub-problem in dermatoscopic classification. The weighted loss improved minority-class performance relative to an unweighted baseline but did not fully resolve this specific confusion — flagged explicitly rather than obscured by the strong overall accuracy figure.

### Grad-CAM: Model Attention Visualization

To verify the model learns genuine diagnostic features rather than spurious shortcuts (hair, ruler markings, vignetting), Grad-CAM was applied to the final convolutional layer for one test example per class.

![Grad-CAM](reports/figures/gradcam_per_class.png)

Across all 7 classes, attention consistently concentrates on the lesion itself rather than incidental artifacts — evidence the model attends to the clinically relevant region even when distracting features (e.g. hair) are present in frame.

---

## Experiment & Data Versioning

- **MLflow** tracks all training runs and the full Optuna search (nested runs), including hyperparameters, per-epoch metrics, and timing:
  ```bash
  mlflow ui --backend-store-uri sqlite:///mlflow.db
  ```
- **DVC** tracks the dataset (`data/`) and the best trained model checkpoint (`checkpoints/`) as versioned artifacts, separately from Git. Pointer files (`data.dvc`, `checkpoints.dvc`) are committed to Git; actual files are retrievable via `dvc pull` against the configured local remote.

---

## Known Limitations / Open Problems

- **Melanoma recall (60.4%) is the most important open problem in this project.** A meaningful fraction of melanomas are misclassified as benign nevi — the highest-stakes error type for this task. Targeted oversampling, focal loss, or a melanoma-vs-rest auxiliary objective are natural next steps.
- **Severe class imbalance remains a fundamental challenge** beyond what weighted loss and stratified splitting fully resolve — classes with very few lesions (`df`: 21 test images, `vasc`: 25) are inherently hard to learn and evaluate reliably.
- **Single-architecture scope.** Only ResNet50 was implemented and evaluated; a comparison against ResNet18 or MobileNetV2 (lighter, potentially more deployable backbones) is future work, not current codebase capability.
- **Diagnostic labels come from varying confirmation methods** (`dx_type`: histopathology, follow-up, expert consensus, confocal microscopy) of differing reliability, treated here as equally reliable ground truth.
- **No external validation set** — performance on genuinely out-of-distribution images (different cameras, skin tones, clinical settings) is unknown and likely worse than reported test-set metrics.
- **This is a research/educational pipeline, not a clinical tool.**

---

## Project Structure

```
├── configs/                    # config.yaml — all hyperparameters and paths
├── data/                       # HAM10000 images + metadata CSV (DVC-tracked, not in Git)
├── reports/
│   └── figures/                # All EDA and results plots referenced in this README
├── src/
│   ├── dataset.py              # data loading, lesion-level split, Dataset class
│   ├── transforms.py           # albumentations train/val pipelines
│   ├── model.py                # ResNet50 construction, freezing logic
│   ├── engine.py               # train/validate epoch loops
│   ├── train.py                # final training run, MLflow logging
│   ├── optuna_search.py        # hyperparameter search with pruning
│   └── utils.py                # logging, checkpointing, early stopping
├── checkpoints/                # best trained model weights (DVC-tracked, not in Git)
├── logs/                       # training logs
├── data.dvc                    # DVC pointer for dataset
├── checkpoints.dvc             # DVC pointer for trained model
├── mlflow.db                   # MLflow experiment tracking database
├── notebooks/                  # EDA and results notebooks
└── requirements.txt
```

> **Note on notebooks:** per course guidance, notebooks are excluded from version control (`notebooks/` is in `.gitignore`). All EDA findings and plots are reproduced directly in this README instead.

---

## Installation & Usage

```bash
# 1. Clone and set up environment
git clone <your-repo-url>
cd HAM10000
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt

# 2. Pull data and model checkpoint via DVC
dvc pull

# 3. Train (uses hyperparameters already set in configs/config.yaml,
#    i.e. the Optuna-found best values)
python -m src.train

# 4. (Optional) Re-run the hyperparameter search
python -m src.optuna_search

# 5. Inspect experiment results
mlflow ui --backend-store-uri sqlite:///mlflow.db
# then open http://localhost:5000
```

---

## References

- Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Sci Data 5, 180161 (2018).
- Dataset: [Kaggle — Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)