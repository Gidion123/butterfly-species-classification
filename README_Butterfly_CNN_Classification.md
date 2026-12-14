# Butterfly Species Classification Using CNN

A deep learning project for **fine-grained butterfly species classification** using a Convolutional Neural Network (CNN) trained from scratch on the Kaggle **Butterfly Image Classification** dataset.

The project focuses not only on obtaining a strong validation score, but also on understanding model behavior through iterative experimentation: starting from a baseline CNN, diagnosing underfitting/overfitting and training instability, and improving the training strategy using Batch Normalization, Dropout, and learning-rate scheduling.

---

## 1. Project Overview

Butterfly species can have highly similar colors, wing patterns, and shapes. This makes butterfly recognition a challenging **fine-grained image classification** problem.

The objective of this project is to build a CNN capable of classifying butterfly images into **75 different species**.

The project follows this workflow:

1. Check the available computational environment.
2. Download and inspect the dataset.
3. Perform exploratory data analysis (EDA).
4. Create a stratified train-validation split.
5. Apply image preprocessing and data augmentation.
6. Train three CNN configurations iteratively.
7. Compare learning curves and quantitative results.
8. Evaluate the best model using classification metrics.
9. Analyze correct and incorrect predictions.
10. Export the best model in Keras `.keras` format.

---

## 2. Dataset

### Source

The dataset used in this project is:

**Butterfly Image Classification**  
Kaggle dataset by `phucthaiv02`

Kaggle identifier:

```text
phucthaiv02/butterfly-image-classification
```

The notebook downloads the dataset programmatically using the Kaggle API:

```python
kaggle.api.dataset_download_files(
    'phucthaiv02/butterfly-image-classification',
    path=output_path,
    unzip=True
)
```

### Dataset Structure

The dataset contains:

- **75 butterfly species/classes**
- **6,499 labeled training records**
- A `train` image directory
- A `test` image directory containing unlabeled images intended for competition submission

The notebook reports approximately:

| Dataset Component | Count |
|---|---:|
| Classes | 75 |
| Labeled training records | 6,499 |
| Training images | ~6,500 |
| Test images | 2,786 |
| Training split used | 5,199 |
| Validation split used | 1,300 |

> Note: the notebook observed a one-file difference between the number of files in the training directory and the number of labeled records in `Training_set.csv`. The CSV is therefore used as the authoritative source for labeled training examples.

### Dataset Files Used

```text
butterfly-dataset/
├── Training_set.csv
├── train/
│   └── *.jpg
└── test/
    └── *.jpg
```

`Training_set.csv` contains:

- `filename` — image filename
- `label` — butterfly species

The test images do not contain labels, so they are **not used for validation or supervised evaluation** in this project.

---

## 3. Problem Definition

### Task

**Multi-class image classification**

Given an image of a butterfly, predict one of 75 possible species.

### Input

RGB butterfly image resized to:

```text
128 × 128 × 3
```

### Output

A probability distribution over 75 classes using:

```text
Softmax
```

The predicted class is the class with the highest probability.

---

## 4. Exploratory Data Analysis

Before training, the notebook investigates:

- Dataset dimensions
- Number of butterfly species
- Missing values
- Number of training and test images
- Class distribution
- Random image samples
- Visual similarity between species

The labeled dataset is relatively balanced, although some species contain more images than others.

This is important because a severely imbalanced dataset could cause the model to favor majority classes. In this dataset, however, the class distribution is sufficiently balanced for the CNN experiments.

### Important Observation

Although the dataset contains thousands of images overall, there are only roughly **70–100 images per class** for many species.

This is relatively small for training a CNN from scratch and creates a meaningful risk of overfitting.

---

## 5. Train-Validation Split

Because the Kaggle `test` folder does not contain labels, it cannot be used as a conventional validation set.

Instead, the labeled training dataset is divided into:

```text
80% Training
20% Validation
```

with stratified sampling:

```python
train_df, val_df = train_test_split(
    df_train,
    test_size=0.2,
    random_state=42,
    stratify=df_train['label']
)
```

This produces approximately:

```text
Training   : 5,199 images
Validation : 1,300 images
```

### Why Stratification?

There are 75 classes, so a random split without stratification could produce an uneven representation of species in the validation set.

Using:

```python
stratify=df_train['label']
```

helps preserve the class distribution between training and validation data.

---

## 6. Image Preprocessing

All images are resized to:

```text
128 × 128
```

Pixel values are normalized from:

```text
[0, 255]
```

to:

```text
[0, 1]
```

using:

```python
rescale=1./255
```

### Training Augmentation

The training set uses:

- Rotation up to 40°
- Width shifting up to 20%
- Height shifting up to 20%
- Shearing up to 20%
- Zoom up to 20%
- Horizontal flipping
- Nearest-neighbor filling

Example:

```python
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
```

### Validation Preprocessing

Validation images receive normalization only:

```python
val_datagen = ImageDataGenerator(
    rescale=1./255
)
```

No augmentation is applied to validation data so that evaluation represents the original, unmodified images.

---

## 7. Model Development Strategy

Instead of selecting one architecture immediately, the project uses an iterative experimental approach.

Each configuration addresses a problem observed in the previous experiment.

### Experiment Flow

```text
Configuration 1
Baseline CNN
     ↓
Undertrained
     ↓
Configuration 2
Deeper CNN + BatchNorm
     ↓
Better capacity, but overfitting + unstable validation
     ↓
Configuration 3
Same architecture + stronger Dropout + LR Scheduling
     ↓
Stable convergence + best validation performance
```

This makes the model development process **diagnosis-driven rather than random hyperparameter search**.

---

# 8. Configuration 1 — Baseline CNN

The first model is intentionally simple and acts as a reference point.

### Architecture

```text
Input: 128 × 128 × 3

Conv2D 32
MaxPooling

Conv2D 64
MaxPooling

Conv2D 128
MaxPooling

GlobalAveragePooling2D

Dense 128
Dropout 0.5

Dense 75 + Softmax
```

### Key Design Choice

`GlobalAveragePooling2D` is used instead of `Flatten`.

After the convolutional blocks, the feature map is:

```text
16 × 16 × 128
```

Using `Flatten()` would create:

```text
16 × 16 × 128 = 32,768
```

values before the dense layer.

This would dramatically increase the number of trainable parameters and increase the risk of overfitting.

Global Average Pooling reduces the representation to:

```text
128
```

values.

### Training

- Optimizer: Adam
- Loss: Categorical Cross-Entropy
- Maximum epochs: 40
- EarlyStopping patience: 8
- `restore_best_weights=True`

### Result

| Metric | Result |
|---|---:|
| Best Validation Accuracy | **57.38%** |
| Best Epoch | **38** |
| Training Accuracy at Best Epoch | **51.86%** |
| Training Time | ~12.4 min |

### Diagnosis

The baseline model was **undertrained**.

Evidence:

- EarlyStopping did not activate.
- The best validation score occurred close to the final epoch.
- Validation accuracy was still improving.
- Training accuracy remained below validation accuracy.

Therefore, the next experiment increased model capacity and allowed more training epochs.

---

# 9. Configuration 2 — Deeper CNN + Batch Normalization

The second configuration adds model capacity and Batch Normalization.

### Changes

1. Add a fourth convolutional block.
2. Increase the final convolutional layer to 256 filters.
3. Add Batch Normalization to each convolutional block.
4. Increase maximum training epochs to 80.

### Architecture

```text
Input: 128 × 128 × 3

Conv2D 32
BatchNormalization
ReLU
MaxPooling

Conv2D 64
BatchNormalization
ReLU
MaxPooling

Conv2D 128
BatchNormalization
ReLU
MaxPooling

Conv2D 256
BatchNormalization
ReLU
MaxPooling

GlobalAveragePooling2D

Dense 256
Dropout 0.5

Dense 75 + Softmax
```

### Training

- Optimizer: Adam
- Loss: Categorical Cross-Entropy
- Maximum epochs: 80
- EarlyStopping patience: 10
- `restore_best_weights=True`

### Result

| Metric | Result |
|---|---:|
| Best Validation Accuracy | **61.77%** |
| Best Epoch | **19** |
| Training Accuracy at Best Epoch | **59.61%** |
| Training Time | ~17.5 min |

### Diagnosis

The model improved by:

```text
61.77% - 57.38% = +4.39 percentage points
```

Batch Normalization also appeared to accelerate convergence because the best validation performance occurred at epoch 19 rather than epoch 38 in the baseline.

However, two new problems appeared.

#### 1. Overfitting

At the end of training:

```text
Training Accuracy   ≈ 69.55%
Validation Accuracy ≈ 59.23%
```

The growing gap indicates that the model was increasingly fitting the training data rather than improving generalization.

#### 2. Training Instability

Validation accuracy fluctuated sharply between epochs.

For example:

```text
Epoch 19 → 61.77%
Epoch 20 → 40.54%
Epoch 21 → 61.00%
```

This behavior suggested that the learning rate was too aggressive near convergence.

These observations motivated Configuration 3.

---

# 10. Configuration 3 — Learning Rate Scheduling + Regularization

Configuration 3 keeps the same architecture as Configuration 2 to make the comparison more controlled.

Two training-related changes are introduced:

### 1. ReduceLROnPlateau

The learning rate is automatically reduced when validation accuracy stops improving.

```python
ReduceLROnPlateau(
    monitor='val_accuracy',
    mode='max',
    factor=0.5,
    patience=5,
    min_lr=1e-6
)
```

The learning rate is reduced by half when validation performance stagnates.

### 2. Increased Dropout

Dropout is increased from:

```text
0.5 → 0.6
```

This adds stronger regularization to reduce overfitting.

### Architecture

The architecture is intentionally kept identical to Configuration 2:

```text
Conv2D 32
BatchNormalization
ReLU
MaxPooling

Conv2D 64
BatchNormalization
ReLU
MaxPooling

Conv2D 128
BatchNormalization
ReLU
MaxPooling

Conv2D 256
BatchNormalization
ReLU
MaxPooling

GlobalAveragePooling2D

Dense 256
Dropout 0.6

Dense 75 + Softmax
```

### Training

- Optimizer: Adam
- Loss: Categorical Cross-Entropy
- Maximum epochs: 80
- EarlyStopping patience: 15
- ReduceLROnPlateau
- `restore_best_weights=True`

### Result

| Metric | Result |
|---|---:|
| Best Validation Accuracy | **81.23%** |
| Best Epoch | **66** |
| Training Accuracy at Best Epoch | **76.34%** |
| Validation Images | **1,300** |

Configuration 3 produced the strongest validation performance.

---

# 11. Experiment Comparison

| Configuration | Best Val Accuracy | Train Acc at Best Epoch | Train-Val Gap | Best Epoch |
|---|---:|---:|---:|---:|
| K1: Baseline | 57.38% | 51.86% | -5.53 pp | 38 |
| K2: Deeper + BatchNorm | 61.77% | 59.61% | -2.16 pp | 19 |
| K3: LR Scheduling + Regularization | **81.23%** | 76.34% | -4.89 pp | 66 |

### Improvement

The final configuration improved validation accuracy from:

```text
57.38% → 81.23%
```

for an overall improvement of:

```text
+23.85 percentage points
```

The largest single improvement occurred from Configuration 2 to Configuration 3:

```text
61.77% → 81.23%
= +19.46 percentage points
```

### Important Finding

Configuration 2 and Configuration 3 use essentially the **same CNN architecture**.

The major changes were:

- Learning-rate scheduling
- Increased dropout
- More patience for EarlyStopping

This demonstrates that model performance is not determined solely by architecture. **Training strategy and regularization can have a substantial impact on generalization.**

---

# 12. Final Model Evaluation

The best model is evaluated on the complete validation set using a dedicated generator with:

```python
shuffle=False
```

This is important because prediction order must correspond exactly to the ground-truth labels.

### Validation Result

The final model achieved:

```text
Validation Accuracy = 81.23%
```

Out of 1,300 validation images:

```text
Correct predictions = 1,056
Incorrect predictions = 244
```

which corresponds to approximately:

```text
81.2% accuracy
```

---

## 13. Classification Report

The final model is evaluated using:

- Precision
- Recall
- F1-score
- Support
- Macro F1
- Weighted F1

The notebook reports:

```text
Macro F1    = 0.812
Weighted F1 = 0.812
```

The close agreement between macro and weighted F1 suggests that the model's performance is relatively balanced across the classes.

### Stronger Classes

Some species with distinctive visual characteristics achieved high recall, including examples such as:

- Zebra Long Wing
- Paper Kite
- Julia
- Scarce Swallow

### More Difficult Classes

The model struggled more with visually similar species, including examples such as:

- Copper Tail
- Large Marble
- Eastern Dapple White
- Clouded Sulphur
- Purplish Copper
- Sootywing

This suggests that the main difficulty is not simply the number of training images per class, but the **fine-grained visual similarity between species**.

---

# 14. Error Analysis

The project also examines examples of correct and incorrect predictions.

Examples of visually confusing pairs include:

```text
Beckers White → Clodius Parnassian
Question Mark → Eastern Coma
Copper Tail → Straited Queen
Metalmark → Banded Peacock
```

These errors are meaningful because the species involved can share:

- Similar colors
- Similar wing patterns
- Similar shapes
- Similar markings

Therefore, the model's errors are not completely random.

The model generally learns the broad visual characteristics of butterflies well, but has more difficulty with subtle features that separate visually similar species.

---

# 15. Why 81.23% Is Not the End Goal

Although 81.23% is a strong improvement over the baseline, this project still has several limitations.

### 1. CNN Trained From Scratch

The model does not use transfer learning from a pretrained image model such as:

- EfficientNet
- MobileNet
- ResNet
- ConvNeXt

A pretrained model could potentially extract stronger low-level and mid-level visual representations.

### 2. Limited Images Per Class

Many classes have only around 70–100 images.

This limits the amount of visual variation available to learn from.

### 3. Low Input Resolution

The model uses:

```text
128 × 128
```

This improves computational efficiency but can remove fine wing-pattern details that are important for species-level classification.

### 4. Configuration 3 Changes Two Variables

Configuration 3 changes both:

- Dropout
- Learning-rate scheduling

Therefore, the exact contribution of each change cannot be isolated from this experiment alone.

A more rigorous ablation study would separately test:

```text
K2 + Dropout only
K2 + LR Scheduling only
K2 + Dropout + LR Scheduling
```

### 5. Randomness

Training contains stochastic components such as:

- Weight initialization
- Data augmentation
- Dropout

Therefore, repeated runs can produce slightly different results.

### 6. Test Set Is Unlabeled

The Kaggle test set is not used for supervised evaluation because ground-truth labels are not available in the downloaded dataset.

Therefore, the reported 81.23% is a **validation result**, not a Kaggle leaderboard/test-set score.

---

# 16. Model Export

The best model is saved in the native Keras format:

```text
best_model_butterfly.keras
```

The notebook uses:

```python
model_3.save("best_model_butterfly.keras")
```

This file contains the trained neural network architecture, learned weights, and relevant model configuration required to reload the model.

### Loading the Model

```python
from tensorflow.keras.models import load_model

model = load_model("best_model_butterfly.keras")
```

---

# 17. Project structure

The Streamlit app loads the saved model directly from the project directory. The training notebook uses paths relative to that same directory.

```text
butterfly_cnn/
├── app.py
├── lib/
├── ui/
├── tests/
├── .streamlit/config.toml
├── Assignment_CNN_Butterfly_ Classification.ipynb
├── best_model_butterfly.keras
├── butterfly-dataset/
│   ├── Training_set.csv
│   ├── Testing_set.csv
│   ├── train/
│   └── test/
├── docs/images/
├── README.md
├── requirements.txt
└── requirements-research.txt
```

The GitHub demo includes both catalogs and 101 labeled training photos. Running the full experiment requires restoring the complete training and test directories. See the [setup instructions](README.md#research-files).

---

# 18. Environment

The notebook was developed on a:

```text
MacBook Pro
Apple M2 Max
12-core CPU
32 GB RAM
38-core GPU
```

The notebook checked TensorFlow GPU availability. In the recorded run, TensorFlow did not detect the GPU, so training was performed using the CPU.

> Performance and training time can differ substantially depending on the TensorFlow installation, hardware acceleration support, and system power/sleep behavior.

---

# 19. Main Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Kaggle API

### Core Deep Learning Components

- `Conv2D`
- `MaxPooling2D`
- `BatchNormalization`
- `GlobalAveragePooling2D`
- `Dense`
- `Dropout`
- `EarlyStopping`
- `ReduceLROnPlateau`
- `ImageDataGenerator`

---

# 20. Reproducibility

The project uses:

```python
random_state=42
```

for the train-validation split.

However, complete bit-for-bit reproducibility is not guaranteed because deep learning training can depend on:

- Random weight initialization
- Data augmentation
- Dropout
- TensorFlow execution
- Hardware-specific operations

For stronger reproducibility, future versions should explicitly set Python, NumPy, and TensorFlow random seeds and document the exact package versions.

---

# 21. Key Findings

The main lessons from the experiments are:

### Finding 1 — The baseline was undertrained

The first CNN reached 57.38% validation accuracy but was still improving when training ended.

### Finding 2 — Increasing capacity helped, but introduced new problems

The deeper CNN with Batch Normalization increased validation accuracy to 61.77%, but later showed overfitting and unstable validation performance.

### Finding 3 — Training strategy had the largest impact

Adding learning-rate scheduling and stronger regularization increased validation accuracy to 81.23%.

### Finding 4 — Architecture alone is not enough

Two very similar architectures can produce substantially different results depending on:

- Learning rate
- Regularization
- Early stopping strategy
- Training duration

### Finding 5 — Remaining errors are mainly fine-grained

The model performs better on visually distinctive species and struggles more with species that have highly similar colors and patterns.

---

# 22. Future Improvements

Potential next steps include:

1. **Transfer Learning**
   - EfficientNetB0/B1
   - MobileNetV2
   - ResNet50
   - EfficientNetV2

2. **Higher Image Resolution**
   - 160×160
   - 224×224
   - 256×256

3. **Systematic Ablation Study**
   - Dropout only
   - LR scheduling only
   - Both combined

4. **Advanced Augmentation**
   - Random contrast
   - Brightness augmentation
   - Random cropping
   - MixUp
   - CutMix

5. **Class-Level Error Analysis**
   - Confusion matrix
   - Top-k accuracy
   - Per-class precision/recall
   - Hard-negative analysis

6. **Cross-Validation**
   - Repeated stratified splits
   - More robust performance estimation

7. **Inference Pipeline**
   - Build a reusable prediction function
   - Return top-1 and top-5 predictions
   - Include confidence scores

8. **Model Deployment**
   - FastAPI
   - Streamlit
   - TensorFlow Serving
   - Lightweight mobile/edge inference

---

# 23. Conclusion

This project demonstrates an iterative approach to building a CNN for fine-grained butterfly species classification.

The baseline CNN achieved **57.38% validation accuracy**. After increasing model capacity and adding Batch Normalization, the score improved to **61.77%**, but the model began to show overfitting and unstable validation behavior.

The final configuration addressed these problems using **learning-rate scheduling and stronger dropout**, achieving a validation accuracy of **81.23%**.

The most important conclusion is that the improvement did not come solely from making the network deeper. The largest performance gain came from improving the **training strategy and regularization**.

The final model is exported as:

```text
best_model_butterfly.keras
```

and can be loaded directly with Keras for future inference, deployment, or integration into a larger machine-learning system.

---

## Dataset Citation

Dataset:

**Butterfly Image Classification — Kaggle**

Dataset identifier:

```text
phucthaiv02/butterfly-image-classification
```

Please review the dataset's current Kaggle page for its applicable license and usage terms before redistributing the dataset or using it in a commercial project.

---

## Author

Developed as a CNN/deep learning image-classification project with an emphasis on:

- Exploratory Data Analysis
- Model architecture design
- Iterative experimentation
- Training diagnostics
- Error analysis
- Model evaluation
- Model export
