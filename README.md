# Amazon ML Challenge 2025: Smart Product Pricing

This repository contains the winning-grade solution for the **Amazon ML Challenge 2025 - Smart Product Pricing**. The objective is to predict the optimal price of products based on their textual descriptions (`catalog_content`) and product images (`image_link`).

## 🚀 Project Overview

Predicting product prices in a massive e-commerce marketplace is a complex task. This solution leverages a multi-modal approach, combining state-of-the-art computer vision (EVA-CLIP), robust NLP feature engineering, and a stacked ensemble of gradient-boosted trees to achieve high accuracy (measured by SMAPE).

### Key Features
- **Multi-Modal Fusion**: Combines visual features from product images with textual features from product catalogs.
- **EVA-CLIP Embeddings**: Uses high-performance Vision-Language models for deep semantic understanding of products.
- **Advanced Feature Engineering**: Robust extraction of Brand, Material, Weight, Volume, and Item Pack Quantity (IPQ).
- **Stacked Ensembling**: A 5-fold cross-validated meta-learner (Ridge Regression) combining LightGBM, XGBoost, and CatBoost.

---

## 🏗️ Architecture

The pipeline follows a modular design, separating feature extraction from model training and ensembling.

### 1. High-Level Pipeline
```ascii
+------------------+      +------------------+
| catalog_content  |      |   image_link     |
|     (Text)       |      |    (Image)       |
+--------+---------+      +--------+---------+
         |                         |
         v                         v
+--------+---------+      +--------+---------+
| NLP & Tabular    |      | EVA-CLIP Visual  |
| Feature Eng.     |      | Feature Extractor|
+--------+---------+      +--------+---------+
         |                         |
         +----------+--------------+
                    |
                    v
         +----------+----------+
         |   Cross-Modal       |
         |   (Text-Image Sim)  |
         +----------+----------+
                    |
                    v
         +----------+----------+
         |  Feature Aggregation|
         |  (Concatenation)    |
         +----------+----------+
                    |
                    v
         +----------+----------+
         |  Stacked Ensemble   |
         | (LGBM, XGB, CatB)   |
         +----------+----------+
                    |
                    v
         +----------+----------+
         |   Final Prediction  |
         |       (Price)       |
         +---------------------+
```

---

## 🛠️ Detailed Methodology

### 🔍 Feature Engineering Pipeline
The project implements a deep feature engineering layer to extract structured information from unstructured data:

| Feature Type | Description |
|--------------|-------------|
| **Textual** | Word counts, uppercase ratios, special character counts, and bullet point analysis. |
| **Tabular** | Brand extraction (multi-word logic), category classification (10+ classes), and material identification. |
| **Numerical** | Robust extraction of **IPQ** (Pack of 12, etc.), **Weight** (oz, lb, g, kg), and **Volume** (fl oz, ml). |
| **Visual** | Dense embeddings (512-768 dims) from EVA-CLIP reduced to 256 dims via PCA. |
| **Cross-Modal** | Cosine similarity and L2 distance between product image and product description embeddings. |

### 🤖 Modeling Strategy
The solution uses a **Stacked Ensemble** approach to minimize variance and improve generalization.

```ascii
Stacked Ensemble Architecture
-----------------------------
Layer 1: Base Models (5-Fold CV)
   |-- LightGBM (GBDT)
   |-- XGBoost (Histogram-based)
   |-- CatBoost (Ordered Boosting)
   
Layer 2: Meta-Learner
   |-- Ridge Regression (Combining OOF predictions)
```

**Target Transformation**: Training is performed on `log1p(price)` to stabilize variance across the wide range of product prices, with final predictions back-transformed using `expm1`.

---

## 📂 Project Structure

- `eva_clip_extraction.py`: Visual and cross-modal feature extraction using EVA-CLIP.
- `text_embeddings_ult.py`: Generates high-quality text embeddings.
- `feature_engineering_v2.py`: Main script for NLP and Tabular feature extraction.
- `nn_model.py`: Neural Network implementation for price regression.
- `stacked_ensemble_robust.py`: Core training script with 5-fold CV and Ridge stacking.
- `baseline_model_v4.py`: High-performance baseline using LightGBM.
- `final_submission_blend.py`: Final script for blending multiple model outputs.

---

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/kushalkou/amazonml.git
cd amazonml
```

### 2. Feature Extraction
Run the feature engineering and visual extraction scripts:
```bash
python feature_engineering_v2.py
python eva_clip_extraction.py
```

### 3. Training & Prediction
Train the stacked ensemble and generate the final submission:
```bash
python stacked_ensemble_robust.py
```

---

## 📊 Evaluation Criteria
Submissions are evaluated based on **SMAPE** (Symmetric Mean Absolute Percentage Error):
$$SMAPE = \frac{1}{n} \sum_{i=1}^{n} \frac{|F_i - A_i|}{(|A_i| + |F_i|)/2}$$
*Where $F_i$ is the predicted price and $A_i$ is the actual price.*

---

## ⚖️ License
This project is licensed under the Apache 2.0 License.
