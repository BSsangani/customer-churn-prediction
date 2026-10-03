# Customer Churn Prediction (Telecom)

Predicting which telecom customers are likely to leave, using Random Forest and XGBoost on the Kaggle Telco Customer Churn dataset (7,043 customers).

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red?style=flat-square)

---

## Results

Both models were tuned with `GridSearchCV` (5-fold stratified CV, optimising ROC-AUC) and evaluated on a held-out 20% test set of 1,409 customers that was never resampled.

| Model | Accuracy | ROC-AUC | Churn recall | Churn precision |
|---|---|---|---|---|
| Random Forest | 76.93% | 0.828 | 0.59 | 0.56 |
| **XGBoost (best)** | **78.00%** | **0.834** | **0.60** | **0.58** |

**How to read this:**
- 26.5% of customers churned, so a model that predicted "stays" for everyone would score 73.5% accuracy. ROC-AUC and churn recall are the more meaningful measures here.
- XGBoost catches **60% of customers who actually churned**, and 58% of the customers it flags really do churn.

![ROC curves](reports/figures/roc_auc_curves.png)
![Confusion matrices](reports/figures/confusion_matrices.png)

---

## Key findings

**Contract type is the strongest churn driver.** It accounts for about a third of XGBoost's feature importance, and the churn rates are very different:

| Contract | Churn rate |
|---|---|
| Month-to-month | 42.7% |
| One year | 11.3% |
| Two year | 2.8% |

Internet service type, paperless billing, payment method and online security were the next most important features.

**Business implication:** month-to-month customers are where retention effort pays off most. Offers that move them onto annual contracts, or bundle add-ons such as online security, target the highest-risk group.

![Churn by contract](reports/figures/churn_by_contract.png)
![Feature importance](reports/figures/feature_importance_xgboost.png)

---

## Approach

1. **EDA:** churn distribution, numeric feature distributions by churn, churn by contract, correlation heatmap
2. **Cleaning:** converted `TotalCharges` to numeric and filled the 11 blank values (new customers with 0 tenure) with the median
3. **Feature engineering:** `AvgMonthlyCharges` (TotalCharges ÷ tenure) and `IsLongTermCustomer` (tenure > 24 months)
4. **Encoding and scaling:** binary mapping, label encoding for multi-class columns, `StandardScaler` fitted on training data only
5. **Class imbalance:** SMOTE applied to the **training set only**, after the train/test split
6. **Modelling:** Random Forest and XGBoost, each tuned with GridSearchCV
7. **Evaluation:** accuracy, ROC-AUC, classification report, confusion matrices, ROC curves, feature importance

---

## Limitations and next steps

- **The cross-validation ROC-AUC (about 0.93) is optimistic.** SMOTE was applied before cross-validation, so synthetic samples leak across the CV folds. The held-out test score of 0.834 is the honest figure. Putting SMOTE inside an `imblearn` pipeline would fix this.
- Label encoding gives the multi-class columns an artificial order. One-hot encoding would be cleaner, though tree models are fairly robust to it.
- The model uses the default 0.5 decision threshold. Tuning the threshold to the cost of a missed churner versus an unnecessary retention offer would make it more useful in practice.
- Possible extensions: SHAP explanations per customer, and a logistic regression baseline for interpretability.

---

## Repository structure

```
customer-churn-prediction/
├── churn_prediction.ipynb   # Full analysis: EDA → modelling → evaluation
├── telco_churn.csv          # Dataset (Kaggle Telco Customer Churn)
├── data_preprocessing.py    # Cleaning, encoding, feature engineering, split + SMOTE
├── train_model.py           # Random Forest and XGBoost training with GridSearchCV
├── evaluate_model.py        # Metrics and plotting helpers
├── models/
│   ├── best_model.pkl       # Trained XGBoost model
│   └── scaler.pkl           # Fitted StandardScaler
├── reports/figures/         # Saved charts
└── requirements.txt
```

The `.py` files contain reusable functions mirroring the notebook steps. The notebook is the main entry point.

---

## How to run

```bash
git clone https://github.com/BSsangani/customer-churn-prediction.git
cd customer-churn-prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```

The dataset is included in the repo. The original is available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

---

## Tech stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · imbalanced-learn (SMOTE) · Matplotlib · Seaborn · Joblib

---

## Author

**Bhavin Sangani**, MSc Data Analytics, De Montfort University
📧 bhavinsangani8070@gmail.com
[LinkedIn](https://linkedin.com/in/bhavin-sangani) · [GitHub](https://github.com/BSsangani)
