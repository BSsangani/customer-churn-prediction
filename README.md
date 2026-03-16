# 📉 Customer Churn Prediction Model

> Predict which telecom customers are likely to churn using Machine Learning (Random Forest & XGBoost)

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red?style=flat-square)
![Accuracy](https://img.shields.io/badge/Accuracy-87%25-green?style=flat-square)

---

## 🎯 Project Overview

Customer churn is one of the biggest challenges in the telecom industry. This project builds a **binary classification model** to predict whether a customer will churn (leave) or stay, enabling businesses to take proactive retention actions.

**Key Results:**
- ✅ 87% Accuracy
- ✅ ROC-AUC Score: ~0.92
- ✅ Handles class imbalance using SMOTE
- ✅ Feature Importance visualised

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── data/
│   └── telco_churn.csv          # Dataset (Kaggle Telco Customer Churn)
│
├── notebooks/
│   └── churn_prediction.ipynb   # Main Jupyter Notebook (full analysis)
│
├── src/
│   ├── data_preprocessing.py    # Data cleaning & feature engineering
│   ├── train_model.py           # Model training (RF + XGBoost)
│   └── evaluate_model.py        # Evaluation metrics & plots
│
├── models/
│   └── best_model.pkl           # Saved trained model
│
├── reports/
│   └── figures/                 # All saved plots/charts
│
├── requirements.txt             # Python dependencies
└── README.md
```

---

## 📊 Dataset

**Source:** [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| Feature | Description |
|---|---|
| `customerID` | Unique customer identifier |
| `tenure` | Months with the company |
| `MonthlyCharges` | Monthly bill amount |
| `TotalCharges` | Total amount charged |
| `Contract` | Month-to-month / One year / Two year |
| `Churn` | **Target**: Yes / No |

> 📥 Download from Kaggle and place in `data/telco_churn.csv`

---

## ⚙️ Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/BSsangani/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset from Kaggle and place in data/ folder

# 5. Run the Jupyter Notebook
jupyter notebook notebooks/churn_prediction.ipynb
```

---

## 🚀 Models Used

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Random Forest | ~85% | ~0.90 |
| XGBoost | ~87% | ~0.92 |

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **ML:** Scikit-learn, XGBoost
- **Data:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Imbalance Handling:** imbalanced-learn (SMOTE)
- **Model Saving:** Joblib

---

## 👤 Author

**Bhavin Sangani**  
MSc Data Analytics – De Montfort University  
📧 bhavinsangani8070@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/bhavin-sangani) | [GitHub](https://github.com/BSsangani)
