# Crop Recommendation System Using Machine Learning

**Case Study No. 188** | **Module:** Supervised Learning – Multi-Class Classification

---

## 1. Introduction
Selecting an unsuitable crop for local soil and climate conditions reduces agricultural productivity and farmer profitability. This project develops a supervised machine learning system that recommends the most suitable crop based on soil nutrient levels and local weather conditions, helping support data-driven crop selection.

## 2. Dataset
The project uses the public crop recommendation dataset (`data/Crop_recommendation.csv`, originally `2,200` records). To match the assignment scope while keeping the original file unchanged, a reproducible, balanced subset of **880 records** (`40` records per crop across **22 crop classes**, sampled with `random_state=42`) was prepared. Each record contains **7 input features**—Nitrogen (`N`), Phosphorus (`P`), Potassium (`K`), `temperature` (°C), `humidity` (%), soil `ph`, and `rainfall` (mm)—and the target crop `label`.

## 3. Methodology
Data validation confirmed **0 missing values** and **0 duplicate rows** in the 880-record subset. The dataset was divided using an **80/20 stratified train-test split** (`704` training records and `176` test records, `random_state=42`) so all 22 crops were equally represented. Three multi-class classifiers were trained and evaluated in `notebooks/crop_analysis.ipynb`: **Decision Tree**, **Random Forest** (`100` trees), and **K-Nearest Neighbours (KNN)** (with `StandardScaler` in a `scikit-learn` pipeline).

## 4. Model Comparison
All three models were evaluated on the 176-record test set using Accuracy, Weighted Precision, Weighted Recall, and Weighted F1-score:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Decision Tree | 97.16% | 97.61% | 97.16% | 97.17% |
| **Random Forest** | **98.86%** | **98.99%** | **98.86%** | **98.86%** |
| KNN | 96.02% | 96.44% | 96.02% | 96.00% |

Feature importance analysis from Random Forest showed **rainfall (21.80%)** and **humidity (20.86%)** as the strongest predictors, followed by **K (17.36%)**, **P (15.11%)**, **N (11.45%)**, **temperature (8.29%)**, and **pH (5.13%)**.

## 5. Model Selection
**Random Forest** was selected as the final model because it achieved the highest performance across every evaluation metric (`98.86%` accuracy and F1-score). Unlike a single Decision Tree, Random Forest averages predictions across 100 trees to reduce overfitting, handles non-linear relationships without requiring feature scaling, and provides interpretable feature importances.

## 6. Deployment
The trained Random Forest model was saved to `model/crop_model.joblib` using **Joblib** so it can be loaded directly without retraining. A user-friendly **Streamlit** web application (`app.py`) was built where users enter the 7 soil and weather parameters to receive the recommended crop, Top 3 model confidence scores, and an advisory disclaimer noting that recommendations are indicative and should be validated with local agricultural expertise.

## 7. Conclusion
The project successfully implemented an end-to-end multi-class crop recommendation pipeline—from data validation and model comparison to feature analysis and an interactive Streamlit web interface—demonstrating that Random Forest can accurately classify suitable crops from soil and weather data.
