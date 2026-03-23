# Diabetes Classification — ML Pipeline

A full machine learning pipeline for predicting diabetes using the [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).

## Overview

Binary classification task predicting whether a patient has diabetes (`Outcome = 1`) based on 8 medical features.

**Dataset:** 768 patients, 8 features, 35% positive class

## Features

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |

## Pipeline

1. **EDA** — Summary stats, class balance, zero-value detection, distribution plots, correlation heatmap, boxplots
2. **Preprocessing** — Zero values in medical columns replaced with column medians, features standardised with `StandardScaler`
3. **Modelling** — 3 models trained with 5-fold stratified cross-validation:
   - Logistic Regression
   - Random Forest
   - Gradient Boosting
4. **Evaluation** — Accuracy, ROC-AUC, classification report, confusion matrices, ROC curves, feature importance

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 70.8% | 0.813 |
| Random Forest | 74.0% | 0.817 |
| **Gradient Boosting** | **76.0%** | **0.826** |

**Top predictors:** Glucose, BMI, Age, DiabetesPedigreeFunction

## Plots

| | |
|---|---|
| ![Outcome](plot_1_outcome.png) | ![Distributions](plot_2_distributions.png) |
| ![Correlation](plot_3_correlation.png) | ![Boxplots](plot_4_boxplots.png) |
| ![Confusion](plot_5_confusion.png) | ![ROC](plot_6_roc.png) |
| ![Importance](plot_7_feature_importance.png) | ![CV](plot_8_cv_comparison.png) |

## Usage

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Run as a script:
```bash
python diabetes_ml.py
```

Or open the notebook:
```bash
jupyter notebook diabetes_ml.ipynb
```

## Requirements

- Python 3.8+
- pandas, numpy, matplotlib, seaborn
- scikit-learn
- jupyter
