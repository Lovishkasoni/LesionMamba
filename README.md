# Lesion-Aware Multi-task MambaVision for Clinically Explainable Diabetic Retinopathy Grading

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)
![CUDA](https://img.shields.io/badge/CUDA-Enabled-green.svg)
![Status](https://img.shields.io/badge/Status-Research-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**A Research-Oriented Deep Learning Framework for Clinically Interpretable Diabetic Retinopathy Grading using MambaVision-Tiny**

*Under Development | Research Project | Publication-Oriented Repository*

</div>

---

## Overview

Diabetic Retinopathy (DR) is one of the leading causes of preventable blindness worldwide and affects millions of diabetic patients every year. Early diagnosis and accurate disease grading are essential for preventing irreversible vision loss.

Although recent deep learning models have achieved impressive classification performance, most operate as **black-box classifiers**, directly predicting DR severity without explicitly learning the retinal lesions that ophthalmologists rely on during diagnosis.

This project investigates whether **lesion-guided representation learning** can improve both **classification performance** and **clinical interpretability**.

Instead of learning only disease grades, the proposed framework jointly learns:

* **Diabetic Retinopathy Grading (Primary Task)**
* **Retinal Lesion Segmentation (Auxiliary Task)**

using a shared **ImageNet-pretrained MambaVision-Tiny backbone**.

By explicitly learning pathological retinal lesions—including **Microaneurysms**, **Hemorrhages**, **Hard Exudates**, and **Soft Exudates**—the network is encouraged to learn clinically meaningful feature representations rather than relying on dataset-specific shortcuts.

---

# Research Motivation

Most existing DR grading models optimize only image-level classification accuracy.

However, ophthalmologists do **not** diagnose diabetic retinopathy by looking at an image holistically.

Instead, they identify retinal abnormalities such as:

* Microaneurysms
* Hemorrhages
* Hard Exudates
* Soft Exudates
* Cotton Wool Spots
* Other retinal lesions

before determining the disease severity.

Traditional CNN- and Transformer-based classifiers often achieve high performance but provide limited insight into **why** a particular prediction was made.

Our central idea is that explicitly learning retinal lesions as an auxiliary task can guide the backbone toward clinically meaningful representations, resulting in a model that is both **more interpretable** and **more robust**.

---

# Research Question

> **Can explicit lesion-guided representation learning improve diabetic retinopathy grading while producing clinically meaningful explanations that align with ophthalmological knowledge?**

---

# Research Hypothesis

We hypothesize that:

* Learning retinal lesion representations encourages the backbone to focus on medically relevant pathological regions.
* Multi-task optimization improves feature quality compared with single-task DR classification.
* Lesion-guided features enhance generalization across retinal imaging datasets.
* Explainability maps generated from lesion-aware models exhibit better correspondence with annotated lesion regions than conventional classification models.

---

# Research Contributions

The primary contributions of this project are:

### 1. Lesion-Aware Representation Learning

Instead of treating lesion prediction as an independent task, lesion supervision is used to encourage the shared backbone to learn clinically meaningful retinal representations for DR grading.

---

### 2. Multi-task Learning Framework

A shared MambaVision-Tiny backbone jointly performs:

* Diabetic Retinopathy Grading
* Retinal Lesion Segmentation

through simultaneous optimization.

---

### 3. Clinically Explainable Deep Learning

The proposed framework evaluates multiple explainability techniques and compares generated attention maps against lesion annotations to assess whether the model focuses on medically relevant retinal structures.

---

### 4. Cross-Dataset Learning

The framework combines multiple public retinal datasets to improve robustness and evaluate generalization across different imaging conditions.

Datasets include:

* APTOS 2019
* IDRiD
* mBRSET

---

### 5. Comprehensive Experimental Analysis

The project includes:

* Baseline comparison
* Multi-task learning evaluation
* Cross-dataset validation
* Explainability comparison
* Ablation studies
* Error analysis
* Statistical evaluation

to provide a rigorous assessment of the proposed framework.

---

# Project Highlights

* ImageNet-pretrained **MambaVision-Tiny** backbone
* Multi-task learning for DR grading and lesion segmentation
* Lesion-guided feature learning
* Clinically interpretable predictions
* Five-class DR grading
* Multi-class retinal lesion segmentation
* Cross-dataset evaluation
* Class imbalance handling
* Mixed precision training (AMP)
* GPU-optimized PyTorch implementation
* Modular and reproducible codebase
* Research-oriented experimentation
* Extensive ablation studies
* Explainability using multiple CAM-based methods
* Publication-ready repository structure

---

# Why This Project?

Unlike conventional DR grading systems that directly classify retinal images, this project investigates whether **learning retinal pathology explicitly** can improve both predictive performance and clinical trustworthiness.

The proposed framework aims to bridge the gap between **high-performing deep learning models** and **clinically interpretable decision-making**, making it more suitable for real-world computer-aided diagnosis systems.

Rather than asking:

> **"What DR grade does this image belong to?"**

the model first learns:

> **"Which retinal lesions are present, and how do they contribute to disease severity?"**

This clinically motivated learning strategy forms the central hypothesis of this research.

---

# Proposed Framework

The proposed framework follows a **multi-task learning paradigm**, where a shared MambaVision-Tiny backbone simultaneously learns global retinal representations for **Diabetic Retinopathy grading** and local pathological features through **retinal lesion segmentation**.

Instead of treating lesion prediction as an independent auxiliary task, lesion supervision encourages the backbone to learn clinically meaningful representations that improve downstream disease grading.

The overall pipeline is illustrated below.

```text
                    Combined Retinal Datasets
         (APTOS 2019 + mBRSET + IDRiD)
                           │
                           ▼
         Image Quality Enhancement & Preprocessing
      (CLAHE • Resize • Normalization • Label Mapping)
                           │
                           ▼
                Data Augmentation (Training)
                           │
                           ▼
     Weighted Sampling + Class-balanced Mini-batches
                           │
                           ▼
        ImageNet Pretrained MambaVision-Tiny Backbone
                 (Shared Feature Extractor)
                           │
          ┌────────────────┴─────────────────┐
          ▼                                  ▼
  Lesion Segmentation Head          DR Classification Head
          │                                  │
          ▼                                  ▼
 Multi-class Lesion Masks           DR Grade Prediction
          │                                  │
          └───────────────┬──────────────────┘
                          ▼
              Joint Multi-task Optimization
                          │
                          ▼
              Clinically Explainable Prediction
                          │
          ┌───────────────┴────────────────┐
          ▼                                ▼
   Explainability Analysis          Performance Evaluation
```

---

# Model Architecture

The proposed network consists of three major components.

## 1. Shared Backbone

The backbone is **ImageNet-pretrained MambaVision-Tiny**, responsible for extracting hierarchical retinal feature representations.

Its responsibilities include:

* Multi-scale feature extraction
* Long-range dependency modeling
* Efficient global context aggregation
* Transfer learning from ImageNet

The backbone is shared between both learning tasks.

---

## 2. Lesion Segmentation Head

The auxiliary decoder predicts pixel-wise lesion masks.

Target lesion categories include:

* Microaneurysms
* Hemorrhages
* Hard Exudates
* Soft Exudates
* Additional lesions (when annotations are available)

The segmentation branch encourages the shared backbone to preserve medically relevant local information.

---

## 3. DR Classification Head

The classification head predicts one of five diabetic retinopathy grades:

| Grade | Description      |
| ----- | ---------------- |
| 0     | No DR            |
| 1     | Mild NPDR        |
| 2     | Moderate NPDR    |
| 3     | Severe NPDR      |
| 4     | Proliferative DR |

The classifier operates on the shared feature representation learned jointly with lesion supervision.

---

# Datasets

The proposed framework combines multiple publicly available retinal imaging datasets to improve robustness and generalization.

| Dataset        | Purpose                    | Labels                   |
| -------------- | -------------------------- | ------------------------ |
| **APTOS 2019** | Primary DR grading         | DR Grades                |
| **mBRSET**     | Additional grading dataset | DR Grades                |
| **IDRiD**      | Lesion-aware supervision   | DR Grades + Lesion Masks |

---

## Why Multiple Datasets?

Each dataset provides complementary information.

### APTOS 2019

* Large grading dataset
* Diverse disease severity
* Primary source for DR classification

---

### mBRSET

* Additional retinal images
* Increased data diversity
* Improved robustness against domain variation

---

### IDRiD

Unlike most DR datasets, IDRiD provides **pixel-level lesion annotations**.

These annotations allow the network to explicitly learn pathological retinal structures instead of relying solely on image-level labels.

---

# Image Preprocessing

High-quality preprocessing is essential for retinal image analysis because illumination conditions, camera devices, and image quality vary considerably across datasets.

The preprocessing pipeline includes:

* CLAHE (Contrast Limited Adaptive Histogram Equalization)
* RGB normalization
* Image resizing (224 × 224)
* Label mapping
* Image quality enhancement

---

## Preprocessing Pipeline

```text
Raw Fundus Image
        │
        ▼
Image Quality Enhancement
        │
        ▼
CLAHE
        │
        ▼
Resize (224×224)
        │
        ▼
Normalization
        │
        ▼
Tensor Conversion
```

---

# Data Augmentation

Data augmentation is applied only during training to improve model robustness and reduce overfitting.

The augmentation pipeline includes:

| Augmentation          | Purpose                 |
| --------------------- | ----------------------- |
| Horizontal Flip       | Orientation invariance  |
| Small Rotation        | Camera angle robustness |
| Brightness Adjustment | Illumination robustness |
| Contrast Adjustment   | Imaging variability     |
| Gaussian Noise        | Sensor noise simulation |
| Random Scaling        | Scale robustness        |
| Random Crop           | Spatial robustness      |

Validation and test images undergo only deterministic preprocessing.

---

# Handling Class Imbalance

Medical datasets frequently exhibit severe class imbalance.

For example, the majority of retinal images belong to the **No DR** category, while severe stages contain relatively few samples.

To mitigate this issue, the proposed framework employs multiple complementary strategies.

### WeightedRandomSampler

Ensures that minority classes are sampled more frequently during training without duplicating images.

---

### Class-Weighted Loss

Assigns larger penalties to misclassification of underrepresented classes.

---

### Data Augmentation

Applied primarily to minority classes to improve feature diversity while avoiding excessive oversampling.

---

### Why Not Heavy Oversampling?

Blindly duplicating minority-class samples increases the risk of overfitting.

Instead, this project combines weighted sampling with realistic augmentation to improve class balance while preserving dataset diversity.

---

# Multi-task Learning Strategy

The framework jointly optimizes two related tasks.

## Primary Task

### Diabetic Retinopathy Grading

Input:

Fundus Image

Output:

* Grade 0
* Grade 1
* Grade 2
* Grade 3
* Grade 4

---

## Auxiliary Task

### Retinal Lesion Segmentation

Input:

Fundus Image

Output:

* Microaneurysms
* Hemorrhages
* Hard Exudates
* Soft Exudates
* Other annotated lesions

---

## Why Multi-task Learning?

Learning lesion representations provides additional supervision to the shared backbone.

Instead of learning generic image features, the model is encouraged to encode retinal abnormalities that are clinically associated with disease severity.

This auxiliary supervision is expected to improve both classification performance and model interpretability.

---

# Loss Function

The network is trained using joint optimization.

The total loss is defined as

```math
L_{total} = L_{classification} + \lambda L_{segmentation}
```

where **λ** controls the contribution of lesion supervision.

---

## Classification Loss

The DR grading branch is optimized using:

* Cross Entropy Loss

with optional class weighting to address imbalance.

---

## Segmentation Loss

The lesion segmentation branch combines:

* Dice Loss
* Binary Cross Entropy (BCE)

This combination encourages both accurate region overlap and stable pixel-wise optimization.

---

# Training Strategy

Training is performed in multiple stages to progressively learn robust retinal representations.

---

## Stage 1 — Baseline Representation Learning

Train the ImageNet-pretrained MambaVision-Tiny backbone using:

* APTOS 2019
* mBRSET

Objective:

Learn generalized retinal representations for diabetic retinopathy grading.

---

## Stage 2 — Lesion-Guided Fine-tuning

Fine-tune the shared backbone using IDRiD.

During this stage, the model jointly learns:

* DR grading
* Lesion segmentation

through multi-task optimization.

---

## Stage 3 — Explainability Evaluation

Generate attention maps using multiple explainability techniques and compare them with ground-truth lesion annotations to assess whether the model attends to clinically relevant retinal regions.

---

# Expected Benefits

Compared with conventional single-task DR classifiers, the proposed framework is expected to:

* Learn clinically meaningful retinal representations
* Improve grading robustness
* Increase feature interpretability
* Better localize pathological regions
* Improve cross-dataset generalization
* Produce explanations that align more closely with ophthalmological knowledge

---
---

# Explainability

Interpretability is a critical requirement for deploying deep learning systems in clinical practice. Rather than relying solely on prediction accuracy, this project investigates whether the proposed model focuses on **clinically relevant retinal lesions** during decision-making.

To evaluate this, multiple Class Activation Mapping (CAM) techniques are employed.

| Method                | Purpose                                               |
| --------------------- | ----------------------------------------------------- |
| Grad-CAM++            | Baseline gradient-based visualization                 |
| LayerCAM              | Fine-grained localization across feature hierarchies  |
| HiResCAM              | High-fidelity localization with improved faithfulness |
| EigenCAM *(Optional)* | Gradient-free qualitative visualization               |

The generated attention maps are compared against ground-truth lesion annotations from the **IDRiD** dataset to assess whether the network attends to medically meaningful retinal regions.

---

# Experimental Design

The proposed framework is evaluated through a comprehensive set of experiments designed to validate both performance and interpretability.

## Baseline Model

A single-task **MambaVision-Tiny** classifier trained only for DR grading.

---

## Proposed Model

A lesion-guided multi-task framework jointly optimized for:

* Diabetic Retinopathy Grading
* Retinal Lesion Segmentation

---

## Cross-Dataset Evaluation

Generalization is evaluated using images from:

* APTOS 2019
* mBRSET
* IDRiD

to assess robustness across different imaging conditions and patient populations.

---

# Evaluation Metrics

## Classification Metrics

| Metric                           | Purpose                                |
| -------------------------------- | -------------------------------------- |
| Accuracy                         | Overall prediction performance         |
| Precision                        | Positive prediction quality            |
| Recall (Sensitivity)             | Ability to detect disease              |
| F1-score                         | Balance between precision and recall   |
| ROC-AUC                          | Discrimination capability              |
| Quadratic Weighted Cohen's Kappa | Agreement with ophthalmologist grading |

---

## Segmentation Metrics

| Metric                        | Purpose                          |
| ----------------------------- | -------------------------------- |
| Dice Score                    | Region overlap accuracy          |
| Intersection over Union (IoU) | Pixel-level segmentation quality |
| Precision                     | Lesion detection accuracy        |
| Recall                        | Lesion coverage                  |

---

## Explainability Evaluation

The quality of generated attention maps is assessed through:

* Visual comparison with lesion annotations
* Qualitative localization analysis
* Clinical relevance assessment
* Failure case analysis

> **Future Work:** Quantitative localization metrics such as Pointing Game Accuracy or IoU between activation maps and lesion masks may be incorporated to provide a more objective evaluation of explainability.

---

# Ablation Studies

To understand the contribution of each component, multiple ablation experiments will be conducted.

| Experiment                                 | Purpose                                  |
| ------------------------------------------ | ---------------------------------------- |
| Baseline MambaVision-Tiny                  | Reference performance                    |
| + Multi-task Learning                      | Effect of lesion supervision             |
| + Different λ values                       | Influence of segmentation loss weighting |
| Weighted vs Unweighted Loss                | Class imbalance analysis                 |
| WeightedRandomSampler vs Standard Sampling | Sampling strategy comparison             |
| CLAHE vs No CLAHE                          | Image enhancement impact                 |
| Different Explainability Methods           | Interpretation comparison                |

These experiments help isolate the contribution of each design decision and validate the proposed research hypothesis.

---

# Results

> **Experiments are currently in progress.**

The following tables will be updated upon completion of training.

## Classification Results

| Model                     | Accuracy | Precision | Recall | F1-score | ROC-AUC | QWK |
| ------------------------- | -------: | --------: | -----: | -------: | ------: | --: |
| Baseline MambaVision-Tiny |        - |         - |      - |        - |       - |   - |
| Proposed Framework        |        - |         - |      - |        - |       - |   - |

---

## Segmentation Results

| Metric     | Score |
| ---------- | ----: |
| Dice Score |     - |
| IoU        |     - |
| Precision  |     - |
| Recall     |     - |

---

## Cross-Dataset Evaluation

| Dataset    | Accuracy | F1-score | QWK |
| ---------- | -------: | -------: | --: |
| APTOS 2019 |        - |        - |   - |
| mBRSET     |        - |        - |   - |
| IDRiD      |        - |        - |   - |

---

# Qualitative Results

Visualizations generated during evaluation will include:

* Original Fundus Image
* Ground Truth DR Grade
* Predicted DR Grade
* Ground Truth Lesion Masks
* Predicted Lesion Masks
* Grad-CAM++
* LayerCAM
* HiResCAM
* Failure Case Analysis

Example placeholders:

```text
outputs/
├── predictions/
├── lesion_masks/
├── gradcam/
├── layercam/
├── hirescam/
├── confusion_matrix.png
├── roc_curve.png
└── training_curves.png
```

---

# Repository Structure

```text
LesionAware-MambaVision/
│
├── configs/
│
├── datasets/
│   ├── aptos2019/
│   ├── idrid/
│   └── mbrset/
│
├── models/
│   ├── backbone.py
│   ├── lesion_head.py
│   ├── grading_head.py
│   ├── fusion.py
│   └── multitask_model.py
│
├── losses/
│   ├── dice_loss.py
│   ├── focal_loss.py
│   └── multitask_loss.py
│
├── trainers/
│
├── evaluation/
│
├── explainability/
│
├── utils/
│
├── checkpoints/
│
├── outputs/
│
├── notebooks/
│
├── train.py
├── evaluate.py
├── inference.py
├── config.py
└── README.md
```

---

# Installation

```bash
git clone https://github.com/<username>/LesionAware-MambaVision.git

cd LesionAware-MambaVision

pip install -r requirements.txt
```

---

# Training

Train the baseline classifier

```bash
python train.py --config configs/baseline.yaml
```

Train the proposed multi-task framework

```bash
python train.py --config configs/multitask.yaml
```

---

# Inference

```bash
python inference.py \
    --image path/to/image.jpg \
    --checkpoint checkpoints/best_model.pth
```

---

# Future Work

Potential research directions include:

* Lesion-guided attention mechanisms
* Dynamic multi-task loss weighting
* Cross-dataset domain adaptation
* Self-supervised retinal pretraining
* Vision-language explanation generation
* Clinical decision support integration
* Lightweight deployment for edge devices
* Validation on additional retinal datasets

---

# Citation

If you find this repository useful in your research, please consider citing it.

```bibtex
@misc{lesionawaremambavision2026,
  title={Lesion-Guided Multi-task MambaVision for Clinically Explainable Diabetic Retinopathy Grading},
  author={Lovishka Soni},
  year={2026},
  note={Work in Progress}
}
```

---

# Acknowledgements

This project makes use of publicly available retinal image datasets provided by the research community.

Special thanks to the authors and maintainers of:

* APTOS 2019 Blindness Detection Dataset
* IDRiD Dataset
* mBRSET Dataset
* NVIDIA MambaVision
* PyTorch
* Albumentations

Their contributions have made this research possible.

---

<div align="center">

## ⭐ If you find this project interesting, consider giving it a star!

**Building clinically interpretable AI systems for trustworthy diabetic retinopathy screening.**

</div>
