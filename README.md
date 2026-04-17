# Imbalanced Text Classification – Disaster Tweets

## Overview

This project implements and compares multiple machine learning models for binary text classification on the **Disaster Tweets dataset**. The focus is on evaluating performance under class imbalance and applying different imbalance handling techniques.

### Models Implemented

* Logistic Regression
* Random Forest
* Neural Network

---

## Dataset

Dataset used: **Disaster Tweets (Kaggle)**
https://www.kaggle.com/datasets/vstepanenko/disaster-tweets/data

Ensure the dataset file is placed in the **root directory** of the project.

---

## Installation

### 1. Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate       
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Execution Instructions

### Run the Full Pipeline

```bash
python main.py
```

This will:

* Preprocess the text data (cleaning, normalization)
* Split the dataset into train, validation, and test sets
* Convert text into TF-IDF features
* Train all models under:

  * No imbalance handling
  * SMOTE
  * Class weighting
* Tune hyperparameters
* Perform threshold optimization
* Evaluate models using multiple metrics
* Save results and plots

---

## Output

### 1. Console Output

Displays:

* Accuracy
* F1-score (macro & weighted)
* ROC-AUC
* PR-AUC
* Precision & Recall (per class)

### 2. Results File

`results.csv` will contain:

* Model name
* Evaluation metrics
* Best threshold
* Best hyperparameters

### 3. Plots

Stored in the `plots/` directory:

* Confusion Matrix
* ROC Curve
* Precision–Recall Curve

Each plot is saved per model and configuration.

---

## Imbalance Handling Techniques Used

* No handling (baseline)
* SMOTE (Synthetic Minority Oversampling)
* Class weighting
* Threshold tuning (decision threshold optimization)

---

## Notes

* Neural Network uses a fixed architecture as per assignment requirements.
* TF-IDF vectorization uses unigrams and bigrams.
* Threshold tuning is done using validation data to maximize F1-score.

---

## Requirements

### Python Version

* Python 3.x

### Main Libraries

* scikit-learn
* pandas
* numpy
* matplotlib
* seaborn
* imbalanced-learn
* tensorflow / keras
