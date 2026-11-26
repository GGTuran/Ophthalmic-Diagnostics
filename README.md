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

```mermaid
flowchart TD
    A["Raw Retinal Fundus Images\n(5,335 Original → 16,242 Augmented)"] --> B["Dual-Stage Image Preprocessing\n(preprocess.py)"]
    
    subgraph Preprocessing_Stage ["Dual-Stage Frequency & Contrast Enhancement"]
        B --> B1["CIELAB Color Space Transformation\n(Decouple L channel from A, B)"]
        B1 --> B2["CLAHE Enhancement\n(clipLimit=2.0, tileGridSize=8x8)"]
        B1 --> B3["2D Discrete Fourier Transform (DFT)\n(Circular High-Pass Filter Mask, r=30)"]
        B2 & B3 --> B4["Weighted Luminance Reconstruction\nL_final = 0.8 L_CLAHE + 0.3 L_Fourier"]
        B4 --> B5["Convert Back to RGB & Standardize (224x224)"]
    end

    B5 --> C["Stratified Data Partitioning\n(70% Train, 15% Validation, 15% Test)"]

    subgraph Feature_Backbones ["Tri-Branch Deep Feature Extraction"]
        C --> D1["Branch 1: EfficientNet-B0\n(Unfrozen: features[7:])\nV_eff ∈ R^1280"]
        C --> D2["Branch 2: VGG16\n(Unfrozen: features[24:])\nV_vgg ∈ R^4096"]
        C --> D3["Branch 3: ViT-Base/16\n(Unfrozen: blocks[-1])\nV_vit ∈ R^768"]
    end

    D1 & D2 & D3 --> E["Serial Early Feature Concatenation\nX_fusion = [V_eff ∥ V_vgg ∥ V_vit] ∈ R^6144"]

    subgraph Fusion_Head ["Hierarchical MLP Classification Head"]
        E --> F1["Linear(6144 → 1024) + BatchNorm1d + ReLU + Dropout(0.5 / 0.4)"]
        F1 --> F2["Linear(1024 → 512) + BatchNorm1d + ReLU + Dropout(0.5 / 0.3)"]
        F2 --> F3["Linear(512 → 10 Logits)"]
    end

    F3 --> G["Softmax Posterior Probability Distribution\nP(y = c | X)"]
    G --> H["Test-Time Augmentation (TTA)\nHorizontal Flip Averaging"]
    H --> I["Final 10-Class Disease Diagnosis & Multi-Branch Grad-CAM XAI"]

    style A fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style Preprocessing_Stage fill:#f3e5f5,stroke:#7b1fa2,stroke-width:1px
    style Feature_Backbones fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px
    style Fusion_Head fill:#fff3e0,stroke:#e65100,stroke-width:1px
    style I fill:#e0f2f1,stroke:#00695c,stroke-width:2px
```

---

### 2. Dual-Stage Image Enhancement Formulation

1. **CIELAB Color Space Transformation**: Fundus images are mapped from standard RGB space to CIELAB space to decouple the luminance channel ($L$) from chromatic information ($a$ and $b$), ensuring contrast enhancement does not introduce chromatic distortions:
   $$\text{RGB} \xrightarrow{\mathcal{T}_{LAB}} \{L, a, b\}$$
2. **Contrast Limited Adaptive Histogram Equalization (CLAHE)**: Applied directly to the $L$ channel across contextual tiles ($8\times8$ grid) with clip limit $\tau = 2.0$:
   $$L_{\text{CLAHE}} = \text{CLAHE}(L; \tau=2.0, \text{grid}=(8, 8))$$
3. **Fourier Domain High-Pass Filtering (2D-DFT)**: The luminance component is transformed to the frequency domain via 2D Discrete Fourier Transform:
   $$F(u, v) = \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} f(x, y) e^{-j 2\pi \left(\frac{ux}{M} + \frac{vy}{N}\right)}$$
   A circular high-pass filter mask $H(u, v)$ with cutoff radius $r=30$ suppresses low-frequency illumination variations while preserving sharp lesion margins:
   $$H(u, v) = \begin{cases} 0, & \text{if } \sqrt{(u - M/2)^2 + (v - N/2)^2} \le 30 \\ 1, & \text{otherwise} \end{cases}$$
4. **Weighted Reconstruction**: The sharpened Fourier edge response is weighted and combined with CLAHE luminance:
   $$L_{\text{final}} = 0.8 \cdot L_{\text{CLAHE}} + 0.3 \cdot \text{Normalize}(\text{IDFT}(F_{\text{shifted}} \cdot H))$$
   The enhanced $L_{\text{final}}$ channel is recombined with original $a, b$ channels and converted back to RGB.

---

### 3. Deep Feature Fusion & Fusion Head Mathematics

Each normalized constituent backbone vector is concatenated along the feature dimension:
$$X_{\text{fusion}} = \left[ V_{\text{eff}} \parallel V_{\text{vgg}} \parallel V_{\text{vit}} \right] \in \mathbb{R}^{D_{\text{total}}}$$
where $D_{\text{total}} = 1280 + 4096 + 768 = 6144$ dimensions.

By **Cover's Theorem on Pattern Separability**, projecting non-linearly separable representations into a higher-dimensional unified space increases the likelihood that the underlying distribution becomes linearly separable. The concatenated descriptor is transformed through two nonlinear blocks:
$$h_1 = \text{Dropout}\left(\text{ReLU}\left(\text{BatchNorm}\left(W_1 X_{\text{fusion}} + b_1\right)\right)\right), \quad W_1 \in \mathbb{R}^{1024 \times 6144}$$
$$h_2 = \text{Dropout}\left(\text{ReLU}\left(\text{BatchNorm}\left(W_2 h_1 + b_2\right)\right)\right), \quad W_2 \in \mathbb{R}^{512 \times 1024}$$
$$z = W_3 h_2 + b_3, \quad W_3 \in \mathbb{R}^{10 \times 512}$$
$$P(y = c \mid X) = \frac{e^{z_c}}{\sum_{j=1}^{10} e^{z_j}}, \quad c \in \{1, 2, \dots, 10\}$$

---

### 4. Two-Phase Transfer Learning & Optimization Regimen

1. **Phase I (Independent Pre-Training)**: EfficientNet-B0, VGG16, and ViT-Base are initialized with ImageNet-1K pre-trained weights. Each model's backbone is frozen while its new 10-class linear projection head is fine-tuned for 10 epochs at base learning rate $\eta = 1\times10^{-4}$.
2. **Phase II (Strategic Layer Unfreezing with Differential Learning Rates)**:
   - **EfficientNet-B0**: Unfreeze the final two MBConv blocks (`features[7:]`).
   - **VGG16**: Unfreeze the final convolutional block (`features[24:]`, from layer 24 onward).
   - **ViT-Base/16**: Unfreeze the final Transformer Encoder block (`blocks[-1]`).
   - **Differential Learning Rates**:
     $$\eta_{\text{backbone}} = 1 \times 10^{-5}, \quad \eta_{\text{fusion\_head}} = 1 \times 10^{-4}$$
3. **Class-Weighted Categorical Cross-Entropy Loss**:
   $$L_{\text{WCE}} = - \sum_{c=1}^{10} w_c \cdot y_c \log(\hat{y}_c), \quad w_c = \frac{N}{10 \cdot N_c}$$
   where $N$ is the total training instances and $N_c$ is the class instance count.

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