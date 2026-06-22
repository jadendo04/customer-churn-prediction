# 📉 Customer Churn Prediction

Predicting customer churn using machine learning on the Telco Customer Churn dataset. This project covers the full ML pipeline — from exploratory data analysis to model explainability with SHAP.

---

## 🏆 Results

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic Regression | 77% | **0.8177** ✓ |
| Random Forest | 77% | 0.8109 |
| XGBoost | 75% | 0.7973 |

> Logistic Regression achieved the best AUC-ROC of **0.8177**, making it the strongest model for this dataset without hyperparameter tuning.

---

## 📁 Project Structure

```
customer-churn-prediction/
├── data/
│   └── telco-churn.csv
├── notebooks/
│   ├── 01_eda.ipynb               # Exploratory data analysis
│   ├── 02_preprocessing.ipynb     # Cleaning, encoding, SMOTE
│   └── 03_modeling.ipynb          # Model training, evaluation, SHAP
├── models/
│   └── best_model.pkl             # Saved XGBoost model
├── requirements.txt
└── README.md
```

---

## 🚀 Setup

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 📊 Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle

- ~7,000 customer records
- Features: contract type, tenure, monthly charges, internet service, and more
- Target: `Churn` (Yes / No)

---

## 🔬 Methodology

### 1. Exploratory Data Analysis
- Churn rate distribution (~26% churn)
- Churn by contract type, tenure, and monthly charges
- Key insight: month-to-month customers churn significantly more

### 2. Preprocessing
- Converted `TotalCharges` to numeric and dropped nulls (~11 rows)
- Removed `customerID` (non-predictive)
- One-hot encoded all categorical features
- Applied **SMOTE** to handle class imbalance in training data

### 3. Modeling
Trained and compared three models:
- Logistic Regression
- Random Forest
- XGBoost

### 4. Explainability
- Used **SHAP** to identify the most influential features driving churn predictions

---

## 🛠️ Libraries Used

| Library | Purpose |
|---|---|
| pandas | Data loading and manipulation |
| scikit-learn | Preprocessing, modeling, evaluation |
| xgboost | Gradient boosting model |
| imbalanced-learn | SMOTE for class imbalance |
| shap | Model explainability |
| seaborn / matplotlib | Data visualization |

---

## 📌 Future Improvements

- Hyperparameter tuning with `GridSearchCV`
- Deploy prediction app with Streamlit
- Add cross-validation for more robust evaluation

---

## 👤 Author

Made by Jaden Do(https://github.com/jadendo04)
