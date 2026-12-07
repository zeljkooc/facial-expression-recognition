# Facial Expression Recognition

A deep learning project for classifying human facial expressions into **7 emotion classes** using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Class Balancing](#class-balancing)
- [Preprocessing and Augmentation](#preprocessing-and-augmentation)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Results](#results)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Author](#author)

## Overview

The model takes a 48×48 grayscale face image and predicts one of seven emotions:
`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`.

The pipeline covers data loading, class balancing, augmentation, training with early stopping, and a detailed evaluation (per-class metrics, confusion matrices and examples of correct and incorrect predictions).

![Samples of each class](images/class_samples.jpg)

## Dataset

- Grayscale images, 48×48 pixels, organized in one folder per emotion class.
- Split: 80% training / 20% validation (`seed=123`).

Expected layout:

```
train/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/
```

The data is imbalanced. Number of samples per class before balancing:

| Class | Samples |
|---|---|
| angry | 3229 |
| disgust | 341 |
| fear | 3294 |
| happy | 5765 |
| neutral | 3941 |
| sad | 3935 |
| surprise | 2552 |

![Class distribution before balancing](images/class_distribution_before.jpg)

## Class Balancing

`disgust` has far too few samples, while `happy` has significantly more than the other classes. To fix this:

- **Undersampling**: `happy` samples are randomly removed down to 3500.
- **Oversampling**: `disgust` samples are randomly duplicated up to 3500.

![Class distribution after balancing](images/class_distribution_after_balancing.jpg)

## Preprocessing and Augmentation

- **Rescaling** from [0, 255] to [0, 1] to reduce the load on the network.
- **Random horizontal flip**, **rotation (10%)** and **zoom (10%)**, so the network doesn't memorize where certain features appear in the image. As a result, the model sees new data in every epoch.

## Model Architecture

| Stage | Layers |
|---|---|
| Preprocessing / augmentation | Rescaling (1/255), RandomFlip (horizontal), RandomRotation (0.1), RandomZoom (0.1) |
| Block 1 | Conv2D (32, 3×3) → BatchNormalization → MaxPooling2D |
| Block 2 | Conv2D (64, 3×3) → BatchNormalization → MaxPooling2D |
| Block 3 | Conv2D (128, 3×3) → BatchNormalization → MaxPooling2D |
| Classifier | Dropout (0.2) → Flatten → Dense (128, ReLU) → Dense (7, softmax) |

## Training

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | Sparse Categorical Crossentropy |
| Batch size | 64 |
| Max epochs | 30 |
| Overfitting protection | Early stopping on `val_accuracy`, patience 5, best weights restored |

![Training curves](images/training_curves.jpg)

## Results

**Validation accuracy: 54.51%** (5764 samples).

![Classification report](images/classification_report.jpg)

Per-class performance (validation set):

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| angry | 0.51 | 0.40 | 0.45 | 764 |
| disgust | 0.24 | 0.49 | 0.33 | 95 |
| fear | 0.36 | 0.21 | 0.27 | 809 |
| happy | 0.69 | 0.85 | 0.76 | 1399 |
| neutral | 0.50 | 0.59 | 0.54 | 1041 |
| sad | 0.43 | 0.38 | 0.40 | 1003 |
| surprise | 0.68 | 0.65 | 0.66 | 653 |

`happy` and `surprise` are recognized best, while `fear` is the hardest class and is most often confused with `sad`, `neutral` and `surprise`.

### Confusion matrices

Normalized confusion matrix on the training set:

![Confusion matrix - training set](images/confusion_matrix_train.jpg)

Normalized confusion matrix on the validation set:

![Confusion matrix - validation set](images/confusion_matrix_validation.jpg)

### Example predictions

Top row: correct predictions. Bottom row: misclassified images (true vs. predicted class).

![Correct and incorrect predictions](images/predictions_examples.jpg)

## Getting Started

### Requirements

- Python 3.9+
- TensorFlow / Keras
- NumPy
- Matplotlib
- scikit-learn

```bash
pip install tensorflow numpy matplotlib scikit-learn
```

### Run

1. Place the dataset in a `train/` folder next to `main.py` (layout above).
2. Run:

```bash
python main.py
```

The script trains the model and displays the plots (class samples, histogram, training curves, confusion matrices, example predictions).

