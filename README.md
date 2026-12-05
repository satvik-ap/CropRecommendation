# Crop Recommendation System Using Machine Learning

**Case Study No. 188** | **Module:** Supervised Learning – Multi-Class Classification

## 1. Project Overview & Objectives

Selecting an unsuitable crop for local soil and climate conditions can reduce yield and profitability. This project uses supervised machine learning to recommend the most suitable crop based on soil nutrient levels and environmental parameters.

**Key Objectives:**
- Prepare and validate a balanced agricultural dataset of ~800–1,000 records.
- Train and compare at least three classifiers: **Decision Tree**, **Random Forest**, and **K-Nearest Neighbours (KNN)**.
- Evaluate models using **Accuracy**, **Precision**, **Recall**, and **F1-score**.
- Perform **feature importance analysis** to identify the key soil and weather drivers.
- Save the best-performing model with **Joblib** and deploy an interactive **Streamlit** web application.

---

## 2. Dataset Details

- **Source File:** `data/Crop_recommendation.csv` (original public dataset: `2,200` records, left unmodified)
- **Selected Subset:** `880` balanced records (`40` records per crop, sampled reproducibly with `random_state=42`)
- **Crop Classes:** `22` unique crops
- **Input Features (`7`):**
  1. `N` — Nitrogen content in soil
  2. `P` — Phosphorus content in soil
  3. `K` — Potassium content in soil
  4. `temperature` — Temperature (°C)
  5. `humidity` — Relative humidity (%)
  6. `ph` — Soil pH
  7. `rainfall` — Rainfall (mm)
- **Target Column:** `label`

---

## 3. Technologies Used

- **Language:** Python 3.14
- **Data & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Machine Learning & Model Persistence:** `scikit-learn`, `joblib`
- **Web Application:** `streamlit`
- **Analysis Environment:** `jupyter`

---

## 4. Project Folder Structure

```text
CropRecommendation/
├── .streamlit/
│   └── config.toml                # Streamlit light-base theme configuration
├── data/
│   └── Crop_recommendation.csv    # Original 2,200-record dataset (unchanged)
├── model/
│   └── crop_model.joblib          # Saved Random Forest classifier
├── notebooks/
│   └── crop_analysis.ipynb        # EDA, preprocessing, model comparison & feature analysis
├── app.py                         # Streamlit crop recommendation web app
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## 5. Data Preprocessing & Train/Test Split

- **Validation Checks:** Confirmed `0` missing values across all 8 columns and `0` duplicate rows in the 880-record subset.
- **Train/Test Split:** Divided using an **80% / 20% stratified split** (`stratify=y`, `random_state=42`):
  - **Training set:** `704` records (`32` per crop)
  - **Testing set:** `176` records (`8` per crop)
- **Feature Scaling:** K-Nearest Neighbours (KNN) is wrapped in a `scikit-learn` `Pipeline` with `StandardScaler` so distance calculations treat all features on a uniform scale.

---

## 6. Model Comparison

All three classifiers were trained on the same 704 training records and evaluated on the 176 test records using **Accuracy**, **Weighted Precision**, **Weighted Recall**, and **Weighted F1-score**:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **Random Forest** | **98.86%** | **98.99%** | **98.86%** | **98.86%** |
| Decision Tree | 97.16% | 97.61% | 97.16% | 97.17% |
| K-Nearest Neighbours (KNN) | 96.02% | 96.44% | 96.02% | 96.00% |

### Why Random Forest Was Selected
- Achieved the **highest score across all four evaluation metrics** (`98.86%` accuracy and F1-score).
- Combines `100` decision trees (`n_estimators=100`), reducing overfitting compared to a single Decision Tree.
- Handles non-linear interactions between soil nutrients and climate features without requiring feature scaling.
- Provides built-in feature importance scores for interpretability.

The trained Random Forest model is saved at `model/crop_model.joblib`.

---

## 7. Feature Importance Analysis

The Random Forest model measured the relative contribution of each feature to crop predictions:

| Feature | Importance |
|---|---:|
| Rainfall (`rainfall`) | 21.80% |
| Humidity (`humidity`) | 20.86% |
| Potassium (`K`) | 17.36% |
| Phosphorus (`P`) | 15.11% |
| Nitrogen (`N`) | 11.45% |
| Temperature (`temperature`) | 8.29% |
| Soil pH (`ph`) | 5.13% |

**Key Takeaway:** Moisture-related environmental factors (**rainfall** and **humidity**) together account for over 42% of the model's decision importance, followed by soil macronutrients (**K**, **P**, **N**).

---

## 8. Installation & Running Locally (macOS)

From the project folder (`/Users/satvik/Documents/CropRecommendation`):

1. **Activate the existing virtual environment (`.venv`):**
   ```bash
   source .venv/bin/activate
   ```

2. **(If setting up from scratch) Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   .venv/bin/streamlit run app.py
   ```
   The app will open in your browser (typically at `http://localhost:8501`).

---

## 9. How to Use the Streamlit Application

1. Enter values for the **7 soil and weather inputs**:
   - **Soil Nutrients:** Nitrogen (`N`), Phosphorus (`P`), Potassium (`K`), and Soil `pH`
   - **Weather Conditions:** Temperature (`°C`), Humidity (`%`), and Rainfall (`mm`)
2. Click **Recommend Crop**.
3. Review the recommended crop card and the **Top 3 Model Confidence Scores** progress bars.

---

## 10. Links (Pending Deployment)

- **GitHub Repository URL:** *Pending (to be added after pushing to GitHub)*
- **Streamlit Community Cloud URL:** *Pending (to be added after deployment)*

---

## 11. Disclaimer

> Recommendations generated by this application are indicative and should be validated with local agricultural expertise before making farming decisions.
