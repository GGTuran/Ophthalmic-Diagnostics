# Advancing Ophthalmic Diagnostics: A Hybrid CNN-Transformer Ensemble with Deep Feature Fusion for Multi-Class Retinal Disease Classification

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-0.16+-orange.svg)](https://pytorch.org/vision/)
[![Timm](https://img.shields.io/badge/timm-0.9+-red.svg)](https://github.com/huggingface/pytorch-image-models)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8.svg?logo=opencv)](https://opencv.org/)
[![CUDA 12.1](https://img.shields.io/badge/CUDA-12.1-green.svg?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Academic Status](https://img.shields.io/badge/Thesis-Pre--Defense-yellow.svg)](https://hstu.ac.bd/)
[![Institution: HSTU](https://img.shields.io/badge/Institution-HSTU%20ECE-teal)](https://hstu.ac.bd/)

> **Undergraduate Thesis (Course Code: ECE 402)**  
> **Department of Electronics and Communication Engineering (ECE)**  
> **Hajee Mohammad Danesh Science and Technology University (HSTU)**, Dinajpur-5200, Bangladesh  
> *Academic Year: 2026 | Session: 2021*

---

## 👥 Authors & Thesis Committee

### Author Details
* **Md. Tayyab Ameri Turan** — *Student ID: `2102112`* — Department of ECE, HSTU
* **Md. Al – Imran** — *Student ID: `2102129`* — Department of ECE, HSTU
* **Tawhid Hasan Santo** — *Student ID: `2102155`* — Department of ECE, HSTU

### Thesis Supervision
* **Supervisor**: **Dr. Nasrin Sultana** (*Corresponding Author*), Associate Professor, Department of Electronics and Communication Engineering, Hajee Mohammad Danesh Science and Technology University (HSTU)  
  *Email*: `nasrinsultana@hstu.ac.bd`
* **Co-Supervisor**: **Dr. Tangina Sultana**, Associate Professor, Department of Electronics and Communication Engineering, Hajee Mohammad Danesh Science and Technology University (HSTU)

---

## 📑 Abstract

Standalone Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) exhibit fundamental representational trade-offs between capturing localized microvascular lesions and global contextual dependencies in retinal fundus imaging. To systematically address this dilemma, this thesis presents a novel **tri-branch hybrid deep learning ensemble framework** for multi-class classification across **ten distinct ocular conditions**. 

Retinal fundus photographs (**16,242 images across 10 categories**, augmented from an initial 5,335-image cohort) were enhanced using a dual-stage preprocessing pipeline incorporating **CIELAB color space decoupling, Contrast Limited Adaptive Histogram Equalization (CLAHE)**, and **Fourier domain circular high-pass filtering (2D-DFT, $r=30$)**. The proposed architecture extracts and normalizes representations from two convolutional backbones (**EfficientNet-B0** and **VGG16**) and a self-attention Vision Transformer (**ViT-Base/16**), concatenating them into a unified **6,144-dimensional feature vector** processed by a hierarchical Multi-Layer Perceptron (MLP) fusion head. 

To overcome gradient instability and catastrophic forgetting across 230.89M total parameters, the network was trained under a **strategic two-phase transfer learning regimen with differential learning rates** ($1\times10^{-5}$ for unfrozen backbone layers, $1\times10^{-4}$ for the fusion head) and **Weighted Categorical Cross-Entropy loss**. Test-Time Augmentation (TTA) with horizontal flip probability averaging was employed during inference.

Gradient-weighted Class Activation Mapping (**Grad-CAM**) visualizations were integrated across all branches to validate clinical explainability against verified anatomical landmarks. The proposed hybrid ensemble achieved an overall **Accuracy of 88.99%**, **Macro Sensitivity of 92.36%**, **Macro Specificity of 98.72%**, **Macro F1-Score of 90.95%**, **Cohen's Kappa ($\kappa$) of 0.8716**, and **Matthews Correlation Coefficient (MCC) of 0.8718**. This delivers a **+10.04% accuracy improvement over standalone deep CNNs** and a **+34.36% gain over handcrafted feature baselines (GLCM/HOG + SVM)**, establishing a dependable, explainable decision-support system for high-throughput ocular screening.

---

## 🎯 Clinical Motivation & Research Objectives

1. **Global Epidemiological Burden**: Over 2.2 billion individuals experience near or distance visual impairment globally, with more than 1 billion cases preventable or treatable if screened early (WHO).
2. **Deficit of Subspecialist Ophthalmologists**: Developing regions and rural clinics face acute clinician shortages, resulting in severe diagnostic bottlenecks and high inter-/intra-observer discordance.
3. **Overcoming the Single-Model Performance Plateau**: Standalone deep learning networks typically plateau between 75% and 80% accuracy when tasked with complex multi-class ocular disease discrimination.
4. **Resolving the Local vs. Global Representational Dichotomy**:
   - **CNNs** (EfficientNet, VGG) possess translation-invariant inductive biases that excel at local lesion textures (microaneurysms, hemorrhages, hard exudates) but have constrained receptive fields that miss global spatial topology.
   - **Vision Transformers** (ViTs) model global contextual dependencies (such as optic cup-to-disc dimensional ratios and vascular arcade architecture) through multi-head self-attention, but lack localized inductive bias and suffer on modest-sized biomedical datasets.
5. **Multi-Pathology Screening (10 Ocular Classes)**: Scaling beyond common 3-to-4 class benchmarks to classify both prevalent sight-threatening conditions and critical rare pathologies with high specificity and sensitivity.

---

## 🔬 Primary Research Contributions

* **Novel Tri-Branch Hybrid Ensemble**: Synergistically fuses multi-scale efficient convolutions (EfficientNet-B0, 1,280-D), deep hierarchical textures (VGG16, 4,096-D), and long-range self-attention dependencies (ViT-Base/16, 768-D) into a unified 6,144-dimensional representation.
* **Dual-Stage Frequency & Contrast Enhancement**: Formulated a dedicated retinal enhancement pipeline in `Preprocessing/preprocess.py` combining CIELAB luminance isolation, CLAHE ($\text{clip}=2.0, \text{grid}=8\times8$), and 2D-DFT circular high-pass filtering ($r=30$) with weighted blending ($I_{final} = 0.8 I_{CLAHE} + 0.3 I_{Fourier}$).
* **Hierarchical MLP Fusion Head**: Designed a projection architecture (`Linear(6144 \rightarrow 1024) \rightarrow BatchNorm \rightarrow ReLU \rightarrow Dropout \rightarrow Linear(1024 \rightarrow 512) \rightarrow BatchNorm \rightarrow ReLU \rightarrow Dropout \rightarrow Linear(512 \rightarrow 10)`) to learn non-linear interactions across architectural representations.
* **Two-Phase Transfer Learning with Differential Learning Rates**: Pre-trains backbones independently (Phase I), followed by selective high-level layer unfreezing (Phase II) where backbone layers are optimized with a conservative rate ($\eta_{backbone} = 1\times10^{-5}$) while the fusion head trains at $\eta_{head} = 1\times10^{-4}$ with class-weighted cross-entropy loss.
* **Systematic Empirical Benchmarking Across 4 Paradigms**: Formulated in `Preprocessing/feature_extraction.ipynb`, `SOTA/SOTA.ipynb`, and `Final/ensemble.ipynb`, rigorously comparing handcrafted features, deep CNN feature extraction, hybrid traditional+deep fusion, and the proposed tri-branch ensemble.
* **Multi-Branch Explainable AI (Grad-CAM)**: Provides transparent spatial heatmaps confirming that the model attends to authentic clinical biomarkers (e.g., optic disc margin blur in Disc Edema, corrugated retinal boundaries in Retinal Detachment).

---

## 📂 Repository & Code Structure

The actual organization of this repository directly reflects the research and thesis experimental workflow:

```text
Ophthalmic Diagnostics/
├── Preprocessing/
│   ├── preprocess.py                 # Dual-stage retinal image enhancement pipeline
│   │                                 # (CIELAB color space decoupling, CLAHE, 2D-DFT Fourier HPF)
│   └── feature_extraction.ipynb      # Baseline experimental paradigms:
│                                     # - Method 1: Traditional Features (GLCM + HOG + Linear SVM)
│                                     # - Method 2: Deep CNN Features (DenseNet-121 + Linear SVM)
│                                     # - Method 3: Hybrid Fusion (DenseNet-121 + GLCM/HOG + Linear SVM)
│                                     # - Stratified 5-Fold validation & baseline metric reporting
│
├── SOTA/
│   ├── base_models.ipynb             # Architectural prototyping & ensemble exploration:
│   │                                 # - Backbone adaptation: EfficientNet-B0, VGG16, SqueezeNet, ViT-Base
│   │                                 # - Aggregation explorations: Concatenation, Squeeze-Excitation,
│   │                                 #   Meta-Learner (Logistic Regression), Soft/Hard Voting
│   └── SOTA.ipynb                    # Comprehensive benchmark of 17 single SOTA architectures:
│                                     # - DenseNet-121, EfficientNet-B0, GoogLeNet, ResNet-50, VGG16,
│                                     #   VGG19, MobileNetV2, AlexNet, Xception, InceptionResNetV2,
│                                     #   ShuffleNetV2, SqueezeNet1.1, ResNet-101, CSPDarkNet53,
│                                     #   ViT-Base-Patch16, MaxViT, PVT-v2
│
├── Final/
│   └── ensemble.ipynb                # Proposed Tri-Branch Custom Ensemble (Method 4):
│                                     # - Phase I: Independent backbone pre-training & checkpointing
│                                     # - Phase II: Unified CustomEnsemble computational graph
│                                     # - Strategic layer unfreezing & differential learning rates
│                                     # - Weighted Categorical Cross-Entropy & ReduceLROnPlateau
│                                     # - Test-Time Augmentation (TTA) with probability averaging
│                                     # - Granular evaluation (Acc, Prec, Recall, F1, Kappa, MCC, AUC)
│                                     # - Tri-Branch Grad-CAM interpretability & visualization
│
└── README.md                         # Official Thesis Documentation & Experimental Reference
```

---

## 🏗️ Methodological Architecture & Workflow

### 1. End-to-End System Pipeline

<p align="center">
  <img src="image.png" alt="End-to-End Methodological Architecture" width="90%">
  <br>
  <em><strong>Figure 1:</strong> Overview of the proposed research methodology — starting from raw fundus images through dual-stage contrast and frequency enhancement, tri-branch deep feature extraction, concatenated fusion head, to multi-class clinical classification.</em>
</p>

---

### 2. Dual-Stage Retinal Preprocessing & Image Enhancement

Retinal fundus images acquired across clinical settings frequently suffer from non-uniform illumination, sensor noise, low contrast around microvascular structures, and camera artifacts. To address this, an automated dual-stage enhancement pipeline is executed:

1. **Color Space Decoupling (CIELAB)**:
   Retinal photographs are first converted from RGB to the CIELAB color space. This cleanly separates lightness (luminance, L) from color components (chrominance, A and B). Applying enhancement strictly to the luminance channel prevents color distortion and shifting, preserving authentic clinical pigmentation.

2. **Contrast-Limited Adaptive Histogram Equalization (CLAHE)**:
   Standard histogram equalization often amplifies background noise in homogeneous regions. CLAHE overcomes this by operating across small local contextual tiles (configured as an 8x8 grid with a clip limit of 2.0). Pixels exceeding the limit are uniformly redistributed across the histogram bins, significantly amplifying subtle lesion edges, exudates, and optic disc boundaries.

3. **Fourier Domain High-Pass Filtering (2D-DFT)**:
   The luminance channel is transformed into the spatial frequency domain using a two-dimensional Discrete Fourier Transform. A circular high-pass filter mask (radius of 30) attenuates low-frequency background illumination gradients while sharpening high-frequency microvascular textures, small hemorrhages, and fine retinal nerve fiber layers.

4. **Weighted Edge & Contrast Blending**:
   The inverse Fourier transform converts the high-pass filtered spectrum back to the spatial domain. The resulting edge-enhanced details are weighted and combined directly with the CLAHE contrast image (using an 80% contrast to 30% edge blend ratio). This blended luminance channel is merged back with the original chromatic channels and converted back to RGB.

---

### 3. Deep Feature Extraction & Hierarchical Fusion Head

Rather than relying on a single network that hits an accuracy ceiling, the proposed framework couples three diverse, pre-trained neural network architectures to extract complementary diagnostic perspectives:

* **EfficientNet-B0 (Multi-Scale Convolutions)**:
  Uses mobile inverted bottleneck convolutions with squeeze-and-excitation attention to capture rich multi-scale convolutional abstractions and fine micro-lesion structures while maintaining an efficient parameter footprint (extracting 1,280 features).
* **VGG16 (Hierarchical Localized Textures)**:
  Uses stacked 3x3 convolutional filters with small receptive fields to build deep textural hierarchies, producing rich spatial descriptions of localized pathological textures from its penultimate layer (extracting 4,096 features).
* **Vision Transformer - ViT-Base/16 (Global Contextual Dependencies)**:
  Partitions the fundus photograph into non-overlapping 16x16 patches and models long-range spatial relationships across the entire posterior pole using multi-head self-attention, capturing macro-structural geometry such as cup-to-disc ratios and vascular arcades (extracting 768 features).

#### Serial Feature Concatenation & Hierarchical MLP Head
* **Feature Concatenation**: The individual normalized feature vectors from all three backbones are combined side-by-side into a unified descriptor containing 6,144 combined features. Unifying localized convolutional textures with global self-attention tokens projects the representations into a richer space where complex disease boundaries are easier to separate.
* **Hierarchical MLP Fusion Head**: A three-stage feedforward neural network processes this combined feature vector:
  * **First Projection Block**: A dense layer projects the 6,144 features down to 1,024 dimensions, followed by Batch Normalization, ReLU activation, and Dropout to eliminate co-adaptation.
  * **Second Refinement Block**: A dense layer compresses the representation from 1,024 down to 512 dimensions, followed again by Batch Normalization, ReLU activation, and Dropout.
  * **Output Classification Layer**: A final dense layer maps the 512 refined features into the 10 diagnostic categories, followed by Softmax to output calibrated posterior class probabilities.

---

### 4. Two-Phase Transfer Learning & Training Regimen

Directly training a 230-million parameter multi-branch hybrid network from scratch on biomedical data causes severe gradient instability and catastrophic forgetting. To ensure stable convergence, a strategic two-phase training protocol was established:

1. **Phase I: Independent Backbone Pre-Training**:
   EfficientNet-B0, VGG16, and ViT-Base are initialized with ImageNet pre-trained weights. Each network is independently fine-tuned on the retinal dataset for 10 epochs while keeping all backbone layers frozen at a learning rate of 0.0001. This allows their individual classification heads to adapt to ophthalmic patterns before full integration.

2. **Phase II: Strategic Layer Unfreezing with Differential Learning Rates**:
   The pre-trained backbones and the newly initialized Fusion Head are assembled into a single unified model. To balance domain-specific adaptation with foundational feature retention, selective unfreezing is performed:
   * Only the final two MBConv blocks of EfficientNet-B0 are unfrozen.
   * Only the final convolutional block of VGG16 is unfrozen.
   * Only the final Transformer Encoder block of ViT-Base is unfrozen.
   * All earlier layers remain completely frozen, meaning over 90% of the network remains locked.

3. **Differential Learning Rate Optimization**:
   The unfrozen backbone layers are trained using a very conservative learning rate (0.00001) to protect pre-trained weights from distortion. Simultaneously, the newly instantiated Fusion Head is optimized ten times faster (0.0001) for rapid learning.

4. **Class-Weighted Loss & Regularization**:
   To counteract severe dataset imbalance (where conditions like Diabetic Retinopathy heavily outnumber rare conditions like Pterygium), training uses Weighted Categorical Cross-Entropy Loss, assigning higher penalties to errors on rare disease classes. Optimization is governed by the Adam optimizer with weight decay, a ReduceLROnPlateau learning rate scheduler, and early stopping.

5. **Test-Time Augmentation (TTA)**:
   During evaluation and inference, each image is evaluated alongside its horizontally flipped version, and the resulting prediction probabilities are averaged to deliver robust and invariant predictions.

---

## 📊 Benchmark Dataset & Distribution Statistics

The dataset was curated from the publicly accessible Mendeley Data repository compiled by Rashid et al. (DOI: [10.17632/s9bfhswzjb.1](https://doi.org/10.17632/s9bfhswzjb.1)). To counteract severe class disparities, offline class-balanced augmentation (random flips, rotations $\pm15^\circ$, affine translations $\pm10\%$, zoom $0.9-1.1\times$, brightness/contrast perturbations) expanded the benchmark from **5,335** to **16,242** standardized fundus photographs.

| Class ID | Diagnostic Category | Clinical Description & Manifestation | Original Samples | Augmented Samples | Augmentation Ratio |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **0** | **Color Fundus** | Normal variants, atypical pigmentation | 101 | 606 | $6.00\times$ |
| **1** | **Diabetic Retinopathy** | Microaneurysms, hemorrhages, hard exudates | 1,509 | 3,444 | $2.28\times$ |
| **2** | **Disc Edema** | Papilledema, optic disc margin blurring | 127 | 762 | $6.00\times$ |
| **3** | **Glaucoma** | Optic cup excavation, RNFL thinning | 1,349 | 2,880 | $2.13\times$ |
| **4** | **Healthy** | Normal retinal anatomy & physiological cup | 1,024 | 2,676 | $2.61\times$ |
| **5** | **Macular Scar** | Chorioretinal scarring, fibrous degeneration | 444 | 1,937 | $4.36\times$ |
| **6** | **Myopia** | Pathological elongation, tessellated fundus | 500 | 2,251 | $4.50\times$ |
| **7** | **Pterygium** | Fibrovascular conjunctival corneal encroachment | 17 | 102 | $6.00\times$ |
| **8** | **Retinal Detachment** | Neurosensory retinal tear & elevation | 125 | 750 | $6.00\times$ |
| **9** | **Retinitis Pigmentosa**| Bone-spicule pigmentation, vessel attenuation | 139 | 834 | $6.00\times$ |
| **Total**| **10 Ocular Categories** | — | **5,335** | **16,242** | **$3.04\times$** |

---

## ⚙️ Model Complexity & Parameter Analysis

| Model Component | Architecture Specification | Model Size (MB) | Total Parameters (M) | Trainable Parameters (M) | Total Layers |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | Compound scaling, MBConv + SE | 15.45 MB | 4.01 M | 1.13 M | 81 |
| **VGG16** | $3\times3$ stacked convolutions | 512.16 MB | 134.26 M | 7.08 M | 15 |
| **ViT-Base/16** | 12-layer MHSA Transformer | 327.30 MB | 85.80 M | 7.09 M | 49 |
| **Hierarchical Fusion Head** | 3-stage Dense + BN + Dropout | 26.05 MB | 6.83 M | 6.83 M | 3 |
| **Proposed Custom Ensemble** | **Tri-Branch Hybrid Network** | **880.96 MB** | **230.89 M** | **22.13 M** | **148** |

> **Computational Efficiency Note**: While the full ensemble incorporates 230.89M parameters, our selective unfreezing protocol restricts active backpropagation to only **22.13M parameters (9.58%)**. This decreases gradient memory overhead by over 90%, enabling full execution and validation on a single NVIDIA RTX 3090 GPU (24GB VRAM).

---

## 📈 Experimental Results & Comparative Evaluation

### 1. Comparative Evaluation Across the Four Methodologies

All paradigms were benchmarked under identical stratified cross-validation conditions on the 10-class dataset:

* **Method 1 (Traditional Handcrafted Features)**: GLCM texture properties (20-D) + HOG edge descriptors (1,764-D) classified via Linear Support Vector Machine (SVM).
* **Method 2 (Deep CNN Feature Extraction)**: High-level 1,024-D deep embeddings extracted from DenseNet-121 classified via Linear SVM.
* **Method 3 (Hybrid Traditional + CNN Feature Fusion)**: Concatenation of GLCM/HOG with DenseNet-121 embeddings (2,808-D total) classified via Linear SVM.
* **Method 4 (Proposed Custom Ensemble)**: The proposed tri-branch architecture (EfficientNet-B0 + VGG16 + ViT-Base) unified via the hierarchical MLP fusion head.

| Experimental Paradigm | Accuracy | Precision | Recall (Sens.) | F1-Score | Cohen's Kappa ($\kappa$) | Specificity | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Traditional (GLCM + HOG + SVM)** | 0.5463 | 0.6100 | 0.5700 | 0.5880 | 0.4649 | 0.9462 | 0.4657 |
| **Deep CNN (DenseNet-121 + SVM)** | 0.7892 | 0.8300 | 0.8300 | 0.8312 | 0.7536 | 0.9751 | 0.7539 |
| **Hybrid (DenseNet + Traditional + SVM)** | 0.7895 | 0.8300 | 0.8400 | 0.8341 | 0.7540 | 0.9752 | 0.7543 |
| **Proposed Custom Ensemble (EffNet+VGG+ViT)** | **0.8899** | **0.9000** | **0.9200** | **0.9095** | **0.8716** | **0.9872** | **0.8718** |

---

### 2. SOTA Literature Comparison

| Study | Proposed Methodology | Number of Classes | Best Accuracy |
| :--- | :--- | :---: | :---: |
| **Choo et al. (2025)** [19] | Transfer Learning (ResNet50, Inception-v3) | 4 | 78.79% |
| **AlShahrani et al. (2025)** [31] | CNN (VGG16) & YOLO | 4 | ~78.80% |
| **Tuwan et al. (2025)** [15] | Convolutional Vision Transformer (CvT) on ODIR-5k | 8 | 69.00% |
| **Shamsan et al. (2023)** [29] | Hybrid Feature Fusion (CNN + Handcrafted) | 3 | 98.50% |
| **Elkenawy et al. (2026)** [30] | EfficientNet & AlexNet | 4 | 93.65% |
| **Our Proposed Framework** | **Tri-Branch CNN-Transformer Hybrid Ensemble** | **10** | **88.99%** |

---

### 3. Granular Per-Class Performance Breakdown

#### Table A: Traditional Baseline (GLCM + HOG + SVM) — `feature_extraction.ipynb`
| Disease Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Color Fundus | 0.39 | 0.32 | 0.35 | 121 |
| Diabetic Retinopathy | 0.63 | 0.73 | 0.68 | 689 |
| Disc Edema | 0.48 | 0.38 | 0.42 | 153 |
| Glaucoma | 0.40 | 0.43 | 0.42 | 576 |
| Healthy | 0.54 | 0.56 | 0.55 | 535 |
| Macular Scar | 0.37 | 0.29 | 0.33 | 388 |
| Myopia | 0.59 | 0.58 | 0.58 | 450 |
| Pterygium | 1.00 | 1.00 | 1.00 | 20 |
| Retinal Detachment | 0.88 | 0.79 | 0.83 | 150 |
| Retinitis Pigmentosa | 0.79 | 0.66 | 0.72 | 167 |

#### Table B: Deep CNN Feature Extraction (DenseNet-121 + SVM) — `feature_extraction.ipynb`
| Disease Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Color Fundus | 0.69 | 0.76 | 0.72 | 132 |
| Diabetic Retinopathy | 0.91 | 0.93 | 0.92 | 659 |
| Disc Edema | 0.90 | 0.91 | 0.91 | 163 |
| Glaucoma | 0.63 | 0.70 | 0.66 | 562 |
| Healthy | 0.74 | 0.71 | 0.72 | 578 |
| Macular Scar | 0.72 | 0.64 | 0.68 | 396 |
| Myopia | 0.81 | 0.78 | 0.79 | 428 |
| Pterygium | 1.00 | 1.00 | 1.00 | 14 |
| Retinal Detachment | 0.95 | 0.99 | 0.97 | 150 |
| Retinitis Pigmentosa | 0.96 | 0.92 | 0.94 | 167 |

#### Table C: Hybrid Traditional + CNN (DenseNet-121 + Traditional + SVM) — `feature_extraction.ipynb`
| Disease Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Color Fundus | 0.69 | 0.80 | 0.74 | 132 |
| Diabetic Retinopathy | 0.91 | 0.94 | 0.92 | 659 |
| Disc Edema | 0.92 | 0.92 | 0.92 | 163 |
| Glaucoma | 0.63 | 0.70 | 0.66 | 562 |
| Healthy | 0.73 | 0.69 | 0.71 | 578 |
| Macular Scar | 0.72 | 0.65 | 0.69 | 396 |
| Myopia | 0.81 | 0.76 | 0.79 | 428 |
| Pterygium | 1.00 | 1.00 | 1.00 | 14 |
| Retinal Detachment | 0.95 | 0.99 | 0.97 | 150 |
| Retinitis Pigmentosa | 0.96 | 0.92 | 0.94 | 167 |

#### Table D: Proposed Custom Ensemble (Method 4) — `Final/ensemble.ipynb`
| Disease Category | Precision | Recall | F1-Score | Support | Clinical Impact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Color Fundus** | **0.77** | **0.93** | **0.84** | 103 | Differentiates normal coloration variants from diseased states |
| **Diabetic Retinopathy** | **0.99** | **0.95** | **0.97** | 585 | Near-zero false-positive rate on high-prevalence microvascular cases |
| **Disc Edema** | **0.91** | **0.98** | **0.94** | 130 | Robust detection of optic disc margin elevation & swelling |
| **Glaucoma** | **0.81** | **0.81** | **0.81** | 489 | **+15.0% absolute F1 gain** over standalone deep CNNs |
| **Healthy** | **0.90** | **0.82** | **0.86** | 455 | High specificity prevents overloading referral centers |
| **Macular Scar** | **0.83** | **0.86** | **0.84** | 329 | Decouples fibrous scarring from acute exudative lesions |
| **Myopia** | **0.88** | **0.89** | **0.89** | 383 | High fidelity across elongated pathological fundus geometry |
| **Pterygium** | **1.00** | **1.00** | **1.00** | 18 | Perfect detection despite severe dataset scarcity |
| **Retinal Detachment** | **0.98** | **1.00** | **0.99** | 127 | **100% Sensitivity (Zero missed surgical referral emergencies)** |
| **Retinitis Pigmentosa**| **0.92** | **0.99** | **0.95** | 142 | Excellent identification of peripheral bone-spicule pigmentation |

---

## 🔍 Explainable AI (Grad-CAM) Visualizations

To validate clinical transparency and build physician trust, Gradient-weighted Class Activation Mapping (**Grad-CAM**) was implemented across each backbone layer:

* **EfficientNet-B0**: Gradient activations computed from the final MBConv block (`features[7]`).
* **VGG16**: Visual activations extracted from the final convolutional layer (`features[28]`, Conv5_3).
* **Vision Transformer (ViT-Base)**: Spatial heatmaps generated by reshaping the patch token dimension ($14\times14$) from the final self-attention encoder block (`blocks[-1]`) via `reshape_transform_vit`.

### Clinical Verification Findings
1. **Healthy & Color Fundus**: Activation weights are distributed uniformly across the standard vascular arcade and healthy macula without abnormal focal concentrations.
2. **Disc Edema**: Intense focal attention is strictly anchored to the elevated optic nerve head and blurred disc margins, accurately reflecting papilledema.
3. **Retinal Detachment**: Attention traces the precise undulating, corrugated perimeter of the detached neurosensory retina, corroborating the model's 100% recall.
4. **Diabetic Retinopathy**: High-gradient heatmaps isolate localized microaneurysms, hemorrhages, and hard exudates.

---

## 💻 Environment Setup & Reproduction Guide

### 1. Hardware & Software Requirements
* **Operating System**: Windows 10/11 or Ubuntu 20.04/22.04 LTS
* **Python**: `3.10+`
* **GPU**: NVIDIA GPU with $\ge 12\text{GB}$ VRAM recommended (Experiments conducted on NVIDIA GeForce RTX 3090, 24GB VRAM, CUDA 12.1)
* **Core Libraries**: PyTorch 2.1+, Torchvision 0.16+, timm, OpenCV, scikit-learn, albumentations, tqdm, matplotlib.

### 2. Dependency Installation
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install timm opencv-python scikit-learn scikit-image albumentations matplotlib seaborn tqdm
```

### 3. Step-by-Step Experimental Execution

#### Step 1: Retinal Image Preprocessing & Dual-Domain Enhancement
Run `Preprocessing/preprocess.py` to apply CIELAB CLAHE and circular Fourier Domain High-Pass Filtering across raw fundus directories:
```bash
python Preprocessing/preprocess.py
```
*Input: Raw 10-class fundus images*  
*Output: Fourier & CLAHE enhanced retinal dataset ready for training*

#### Step 2: Feature Extraction & Baseline Evaluations
Open and run `Preprocessing/feature_extraction.ipynb`:
* Extracts Haralick GLCM features and HOG descriptors.
* Trains and evaluates the Linear SVM classifier (**Method 1: 54.63% Accuracy**).
* Extracts 1,024-D deep embeddings from DenseNet-121 (**Method 2: 78.92% Accuracy**).
* Evaluates the hybrid concatenated feature space (**Method 3: 78.95% Accuracy**).

#### Step 3: Single-Model SOTA Benchmarking & Prototyping
* Run `SOTA/SOTA.ipynb` to evaluate 17 standalone backbones (DenseNet, EfficientNet, VGG, ResNet, MobileNet, ViT, MaxViT, PVT, etc.) across 10 classes.
* Run `SOTA/base_models.ipynb` to analyze candidate backbones and explore preliminary aggregation strategies.

#### Step 4: Final Custom Ensemble Training & Grad-CAM Analysis
Open and run `Final/ensemble.ipynb`:
* **Cell 8–12**: Phase I independent pre-training of EfficientNet-B0, VGG16, and ViT-Base with saved checkpoints (`efficientNetB0_freezed.pth`, `vgg16_freezed.pth`, `vit_freezed.pth`).
* **Cell 25–28**: Instantiates the unified `CustomEnsemble` with the 6,144-dimensional hierarchical MLP fusion head.
* **Phase II Execution**: Selective unfreezing (`features[7:]` in EffNet, `features[24:]` in VGG, `blocks[-1]` in ViT) with differential learning rates ($10^{-5}$ backbones, $10^{-4}$ fusion head).
* **Cell 29**: Comprehensive multi-metric evaluation with Test-Time Augmentation (TTA).
* **Cell 33–35**: Multi-branch Grad-CAM generation with custom ViT token reshaping.

---

## 📜 Declarations & Academic Ethics

* **Institutional Affiliation**: Hajee Mohammad Danesh Science and Technology University (HSTU), Dinajpur-5200, Bangladesh.
* **Funding**: This research did not receive any external grants from public, commercial, or not-for-profit funding agencies.
* **Conflict of Interest**: The authors declare no competing financial or personal conflicts of interest.
* **Dataset Availability**: The retinal fundus photographs analyzed in this thesis originate from the open-access Mendeley Data repository compiled by Rashid et al. (DOI: [10.17632/s9bfhswzjb.1](https://doi.org/10.17632/s9bfhswzjb.1)).

---

## 👥 Authors & Supervision

### Authors
* **Md. Tayyab Ameri Turan** (Student ID: `2102112`)
* **Md. Al – Imran** (Student ID: `2102129`)
* **Tawhid Hasan Santo** (Student ID: `2102155`)  
*Session: 2021*

### Supervision
* **Supervisor**: **Dr. Nasrin Sultana**, Professor, Department of ECE, HSTU
* **Co-Supervisor**: **Dr. Tangina Sultana**, Professor, Department of ECE, HSTU

### Department & University
* **Department of Electronics and Communication Engineering (ECE)**
* **Hajee Mohammad Danesh Science and Technology University (HSTU)**, Dinajpur-5200, Bangladesh.