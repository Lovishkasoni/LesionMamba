# Lesion-Aware MambaVision for Diabetic Retinopathy Grading

> A Multi-task Learning Framework for Clinically Explainable Diabetic Retinopathy Grading using MambaVision-Tiny

---

## Overview

Diabetic Retinopathy (DR) is one of the leading causes of preventable blindness worldwide. Early diagnosis through automated retinal image analysis can significantly improve patient outcomes.

This project proposes a **Lesion-Aware Multi-task Learning Framework** based on **MambaVision-Tiny** for automatic **Diabetic Retinopathy Grading**.

Unlike conventional classification models that directly predict DR grades from retinal images, the proposed framework explicitly learns **retinal lesion representations** (Microaneurysms, Hemorrhages, Hard Exudates, Soft Exudates, etc.) while simultaneously performing disease grading.

This allows the backbone to focus on clinically meaningful pathological regions, making the model more robust and interpretable.

---

# Key Features

- MambaVision-Tiny (ImageNet Pretrained)
- Lesion-aware Multi-task Learning
- Diabetic Retinopathy Grading (5 Classes)
- Auxiliary Lesion Segmentation
- Explainable AI (LayerCAM / EigenCAM / Grad-CAM++)
- Class Imbalance Handling
- Comprehensive Evaluation Metrics

---

# Proposed Architecture

```text
                          Combined Retinal Datasets
 ┌──────────────────────────────────────────────────────────────────────────┐
 │                                                                          │
 │  • IDRiD (DR Grades + Lesion Masks)                                      │
 │  • APTOS 2019 (DR Grades)                                                │
 │  • mBRSET (DR Grades)                                                    │
 │                                                                          │
 └──────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
                    Image Quality Enhancement & Preprocessing
               (CLAHE • Resize 224×224 • Normalization)
                                     │
                                     ▼
                      Data Augmentation (Training Only)
     Horizontal Flip • Rotation • Brightness • Contrast • Gaussian Noise
                                     │
                                     ▼
                Class Balancing (WeightedRandomSampler)
                                     │
                                     ▼
          ┌───────────────────────────────────────────────────────┐
          │                                                       │
          │       MambaVision-Tiny (ImageNet Pretrained)          │
          │                                                       │
          │         Shared Multi-scale Feature Extractor          │
          │                                                       │
          └───────────────────────────────────────────────────────┘
                           │                        │
                           │                        │
                           ▼                        ▼
              Lesion-aware Decoder          DR Classification Head
                           │                        │
                           ▼                        ▼
          ┌──────────────────────┐      ┌────────────────────────┐
          │ Microaneurysms       │      │ Grade 0 (No DR)        │
          │ Hemorrhages          │      │ Grade 1                │
          │ Hard Exudates        │      │ Grade 2                │
          │ Soft Exudates        │      │ Grade 3                │
          │ Optic Disc           │      │ Grade 4 (PDR)          │
          └──────────────────────┘      └────────────────────────┘
                           │                        │
                           └──────────────┬─────────┘
                                          │
                                          ▼
                            Joint Multi-task Optimization
                    Classification Loss + Dice Loss + BCE/Focal Loss
                                          │
                                          ▼
                               Lesion-aware MambaVision
                                          │
                    ┌─────────────────────┴─────────────────────┐
                    ▼                                           ▼
          DR Grade Prediction                       Lesion Segmentation
                    │                                           │
                    └─────────────────────┬─────────────────────┘
                                          ▼
                         Clinical Validation using Lesion Masks
                                          │
                                          ▼
                              Performance Evaluation Metrics
               Accuracy • Precision • Recall • F1-score • AUC • Cohen's Kappa
```

---

# Datasets

This project combines three public retinal datasets.

| Dataset | Purpose |
|----------|----------|
| **IDRiD** | DR Grading + Lesion Segmentation |
| **APTOS 2019** | DR Grading |
| **mBRSET** | DR Grading |

---

# Data Preprocessing

The preprocessing pipeline includes

- CLAHE
- Image Resizing (224×224)
- RGB Normalization
- Image Quality Enhancement

---

# Data Augmentation

Training augmentations

- Horizontal Flip
- Random Rotation
- Random Brightness
- Random Contrast
- Gaussian Noise
- Random Crop
- Random Scaling

Validation

- Resize
- Normalize

---

# Handling Class Imbalance

To improve minority class learning

- WeightedRandomSampler
- Class Weighted Loss
- Balanced Mini-batches

---

# Multi-task Learning

The network jointly learns

### Primary Task

Diabetic Retinopathy Grading

- Grade 0
- Grade 1
- Grade 2
- Grade 3
- Grade 4
  

### Auxiliary Task

Lesion Segmentation

- Microaneurysms
- Hemorrhages
- Hard Exudates
- Soft Exudates
- Optic Disc

Learning lesion representations enables the backbone to produce clinically meaningful features for DR grading.

---

# Loss Function

The total loss is

```
Ltotal = Lclassification + λ × Lsegmentation
```

Classification Loss

- Cross Entropy Loss

Segmentation Loss

- Dice Loss
- Binary Cross Entropy (BCE)

---

# Explainability

To improve clinical trustworthiness, multiple Explainable AI techniques are used.

- LayerCAM
- EigenCAM
- Grad-CAM++

The generated attention maps are compared with lesion annotations from IDRiD to verify whether the model focuses on clinically relevant retinal lesions.

---

# Evaluation Metrics

Classification

- Accuracy
- Precision
- Recall
- F1-score
- AUC
- Cohen's Kappa

Segmentation

- Dice Score
- IoU
- Precision
- Recall

Explainability

- Visual comparison with lesion masks

---

# Training Strategy

### Stage 1

Fine-tune MambaVision-Tiny on

- APTOS 2019
- mBRSET

to learn generalized retinal representations.

---

### Stage 2

Fine-tune using IDRiD

The shared backbone simultaneously learns

- DR Grading
- Lesion Segmentation

---

### Stage 3

Generate Explainability Maps

- LayerCAM
- EigenCAM
- Grad-CAM++

and compare them with lesion masks.

---

# Project Structure

```
LesionAware-MambaVision/
│
├── datasets/
│   ├── aptos2019/
│   ├── idrid/
│   └── mbrset/
│
├── models/
│   ├── mambavision.py
│   ├── decoder.py
│   └── multitask_model.py
│
├── train.py
├── test.py
├── inference.py
├── utils.py
│
├── checkpoints/
├── outputs/
├── explainability/
│
└── README.md
```

---

# Tech Stack

- Python
- PyTorch
- Transformers
- MambaVision
- Albumentations
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

# Future Work

- Self-supervised retinal pretraining
- Semi-supervised lesion learning
- Multi-modal retinal analysis
- Cross-dataset domain adaptation
- Clinical deployment

---

# License

This project is developed for academic and research purposes.

---

# Author

Lovishka Soni


# Acknowledgements

- NVIDIA MambaVision
- IDRiD Dataset
- APTOS 2019 Blindness Detection
- mBRSET Dataset
- PyTorch
