# 🌾 Automated Soil Type & Nutrient Quality Classification (KNN vs SVM vs Decision Tree)

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
[![Algorithms](https://img.shields.io/badge/Algorithms-KNN%20%7C%20SVM%20%7C%20Decision%20Tree-success.svg)](https://github.com/Apon-The-Bot)
[![Author](https://img.shields.io/badge/Author-Md.%20Amanullah%20Sheikh%20Apon-teal.svg)](https://github.com/Apon-The-Bot)

An end-to-end computer vision and machine learning system for high-throughput, non-destructive classification of agricultural soil varieties. The pipeline extracts a **96-dimensional multimodal handcrafted feature space** from soil surface photographs and compares **K-Nearest Neighbors (KNN)**, **Support Vector Machines (SVM)**, and **Decision Trees** with full ROC/AUC curves, confusion matrices, and multi-class benchmarking.

> **Developer & Research Contributor:** Md. Amanullah Sheikh Apon  
> **Contact:** [mdamanullahsheikhapon@gmail.com](mailto:mdamanullahsheikhapon@gmail.com)  
> **Portfolio:** [https://apon-the-bot.github.io](https://apon-the-bot.github.io)

---

## 📊 Benchmark Performance & Results

All models were evaluated on an independent test dataset of **275 samples** evenly distributed across 6 soil categories:

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | Top Class Strengths |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Decision Tree** | **91.27%** | **91.96%** | **91.27%** | **91.36%** | Loam Soil (100%), Yellow Soil (97.8%) |
| **SVM (RBF Kernel)** | **90.91%** | **91.42%** | **90.91%** | **90.90%** | Loam Soil (100%), Laterite (95.7%) |
| **KNN (K-Nearest Neighbors)** | **89.09%** | **89.19%** | **89.09%** | **89.19%** | Loam Soil (100%), Cinder (93.5%) |

---

## 🎯 6 Soil Varieties Classified

1. **Black Soil** (Rich in organic matter and clay minerals)
2. **Cinder Soil** (Volcanic/porous mineral composition)
3. **Laterite Soil** (High iron and aluminium content, tropical origin)
4. **Loam Soil** (Optimal agricultural balance of sand, silt, and clay — **100% classification precision**)
5. **Peat Soil** (High organic content, acidic composition)
6. **Yellow Soil** (Hydrated iron oxide-rich agricultural soil)

---

## 🔬 96-Dimensional Feature Engineering Pipeline

Instead of naive pixel passing, the raw photographs are processed through an industrial-grade computer vision pipeline:

```
Input Soil Image (250x250)
        │
        ├── 1. Color Features (14)
        │       ├── RGB Mean & Std (6)
        │       ├── Grayscale Mean & Std (2)
        │       └── HSV Color Space Mean & Std (6)
        │
        ├── 2. Shape & Morphology (5)
        │       └── Area, Perimeter, Aspect Ratio, Extent, Solidity
        │
        ├── 3. Texture Descriptors (6)
        │       └── GLCM: Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM
        │
        ├── 4. Local Binary Patterns (60)
        │       └── LBP Texture Histogram (P=8, R=1.0)
        │
        ├── 5. Surface Roughness (6)
        │       └── Sobel Gradient Magnitude & Color Variation
        │
        └── 6. Statistical Moments (5)
                └── Mean, Variance, Standard Deviation, Skewness, Kurtosis
```

---

## 📁 Repository Structure

```
├── DataSet/                    # Raw categorized soil imagery
├── dataset_split/              # Stratified Train / Validation / Test sets
├── models/
│   ├── knn_model.pkl           # Trained K-Nearest Neighbors Classifier
│   ├── svm_model.pkl           # Trained Support Vector Machine
│   ├── dt_model.pkl            # Trained Decision Tree Classifier
│   ├── soil_metrics.json       # Exact numerical metrics, ROC-AUC & confusion matrix
│   ├── performance_comparison.png
│   ├── confusion_matrix_knn.png
│   ├── confusion_matrix_svm.png
│   └── roc_curve_knn.png
├── train_model.py              # Feature extraction & multi-model training pipeline
├── split_dataset.py            # Stratified train/val/test splitting
├── main.py                     # Web API inference engine
└── requirements.txt            # Dependencies
```

---

## 🚀 How to Run

```bash
# 1. Clone repository
git clone https://github.com/Apon-The-Bot/soil-type-classification-ai.git
cd soil-type-classification-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train models & generate benchmark metrics
python train_model.py

# 4. Run inference application
python main.py
```
