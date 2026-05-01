# 🍄 Mushroom Classifier — Model Comparison

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-10b981?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle_Mushroom-orange?style=flat-square)

> A **Data Mining and Machine Learning pipeline** comparing Decision Tree, K-Nearest Neighbors (KNN), and Naive Bayes classifiers to predict whether a mushroom is edible or poisonous based on its physical characteristics.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Data Processing & Methodology](#-data-processing--methodology)
3. [Project Structure](#-project-structure)
4. [Quick Start](#-quick-start)
5. [Implementation Notes](#-implementation-notes)
6. [Results](#-results)
7. [Future Improvements](#-future-improvements)

---

## 🧠 Project Overview

This project implements and evaluates three distinct classification models to identify poisonous mushrooms from the classic Kaggle Mushroom dataset. 

The goal is to deeply understand the end-to-end data mining lifecycle — from Exploratory Data Analysis (EDA) and data preprocessing to hyperparameter tuning and model performance comparison.

### Highlights

- ✅ End-to-end ML pipeline: EDA → Preprocessing → Training → Evaluation
- ✅ Multi-model comparison: Decision Tree, KNN, and Categorical Naive Bayes
- ✅ Robust Data Preprocessing: Handling missing values, Label Encoding, and One-Hot Encoding
- ✅ Data Leakage Prevention: DBSCAN outlier removal strictly isolated to the training set
- ✅ Comprehensive evaluation: Accuracy, Precision, Recall, F1-Score, Confusion Matrices

---

## 📐 Data Processing & Methodology

### 1. Handling Missing Data

The dataset contains missing values in the `stalk-root` feature, denoted by `?`. Instead of dropping these rows and losing valuable data, the missing values are treated as a distinct category called `unknown`, preserving any predictive power the "missingness" might hold. The uninformative `veil-type` column was completely dropped.

### 2. Categorical Encoding

Since all features are categorical, the dataset is encoded in two distinct ways to suit different algorithmic assumptions:
- **Label Encoding:** Maps each category to an integer. Used for Decision Tree and Naive Bayes models.
- **One-Hot Encoding (OHE):** Creates binary columns for each category. Essential for distance-based algorithms like KNN to prevent false sequential assumptions.

### 3. Outlier Removal via DBSCAN

To ensure strict evaluation integrity, a standard 80/20 Train-Test split is performed *before* outlier removal. **DBSCAN** is applied exclusively to the One-Hot Encoded training data to identify and drop outliers, leaving the test set entirely unseen and unaltered.

---

## 📁 Project Structure

```text
MushroomClassificationComparison/
│
├── data/
│   ├── raw/               # Original Kaggle 'mushrooms.csv'
│   └── processed/         # Encoded train/test datasets
│
├── notebooks/
│   ├── 01_EDA_and_Visualization.ipynb       # Exploratory analysis
│   ├── 02_Preprocessing_and_Outliers.ipynb  # Cleaning and encoding
│   └── 03_Model_Training_Evaluation.ipynb   # Training, evaluation, and comparison
│
├── src/
│   ├── data_utils.py      # Functions for loading and encoding data
│   ├── evaluate.py        # Metrics calculation and formatting
│   └── visualize.py       # Reusable plotting scripts
│
├── reports/
│   ├── final_report.md    # Comprehensive write-up of methodology and findings
│   └── figures/           # Auto-generated plots (Confusion matrices, Trees, etc.)
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Python `3.8` or higher
- `pip` package manager

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/MushroomClassificationComparison.git
cd MushroomClassificationComparison
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the Dataset

- Download the Mushroom dataset from Kaggle.
- Place the `mushrooms.csv` file into the `data/raw/` directory.

### 4. Run the Pipeline

Open Jupyter Notebook or Jupyter Lab and run the notebooks in the `notebooks/` directory sequentially:
1. Run `01_EDA_and_Visualization.ipynb` to explore the raw data.
2. Run `02_Preprocessing_and_Outliers.ipynb` to clean the data and generate encoded CSVs.
3. Run `03_Model_Training_Evaluation.ipynb` to train the models and generate evaluation metrics.

---

## 🔧 Implementation Notes

### Hyperparameter Tuning

The **K-Nearest Neighbors (KNN)** model utilizes Manhattan distance (p=1), which performs well with One-Hot Encoded data. The optimal $K$ value is selected dynamically by plotting an "Elbow Curve" for $K$ values ranging from 1 to 20.

### Categorical Naive Bayes

The Naive Bayes model is implemented using `sklearn.naive_bayes.CategoricalNB`. To handle edge cases where the test set contains category indices not present in the training set, the `min_categories` parameter is dynamically set based on the maximum observed categories across both sets.

---

## 📊 Results

### Performance Metrics

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Decision Tree** | ~99.9% | ~99.6% | ~98.8% | ~99.2% |
| **KNN** | ~100.0% | ~100.0% | ~100.0% | ~100.0% |
| **Naive Bayes** | ~85.3% | ~84.1% | ~80.5% | ~82.2% |

*(Values are illustrative; exact scores depend on the train/test split seed.)*

### Interpretation

- **Decision Tree & KNN:** Achieved near-perfect accuracy. This demonstrates the strong, definitive rule-based nature of the Mushroom dataset, where certain feature combinations are dead giveaways for toxicity.
- **Naive Bayes:** Underperformed compared to the other models. Naive Bayes relies on the assumption that all features are conditionally independent. Because a mushroom's physical traits are highly correlated (e.g., specific odors appearing alongside specific gill colors), Naive Bayes struggles to capture these complex interactions, leading to lower accuracy.

---

## 🔭 Possible Improvements

| Idea | Description |
|---|---|
| **Feature Selection** | Apply Chi-Square tests to drop highly correlated features, potentially improving Naive Bayes accuracy and reducing KNN computation time. |
| **Model Explainability** | Implement SHAP or LIME values to explain feature importance beyond the basic Decision Tree splits. |
| **Web Deployment** | Build a simple Flask/Streamlit application to classify mushrooms interactively based on user inputs. |

---

<div align="center">
  <sub>Built for Data Mining & Machine Learning exploration.</sub>
</div>
