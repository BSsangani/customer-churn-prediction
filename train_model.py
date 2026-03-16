# src/train_model.py
# ============================================================
# Customer Churn Prediction — Model Training
# Author: Bhavin Sangani
# ============================================================

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """
    Train a Random Forest with GridSearchCV hyperparameter tuning.
    """
    print("🌲 Training Random Forest with GridSearchCV...")

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "class_weight": ["balanced"]
    }

    rf = RandomForestClassifier(random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_rf = GridSearchCV(
        rf, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=1
    )
    grid_rf.fit(X_train, y_train)

    best_rf = grid_rf.best_estimator_
    print(f"✅ Best RF Params: {grid_rf.best_params_}")
    print(f"   CV ROC-AUC: {grid_rf.best_score_:.4f}")
    return best_rf


def train_xgboost(X_train, y_train) -> XGBClassifier:
    """
    Train XGBoost with GridSearchCV hyperparameter tuning.
    """
    print("\n⚡ Training XGBoost with GridSearchCV...")

    # Calculate scale_pos_weight for imbalance (if SMOTE not used)
    neg = np.sum(y_train == 0)
    pos = np.sum(y_train == 1)
    scale = neg / pos if pos > 0 else 1

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0]
    }

    xgb = XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_xgb = GridSearchCV(
        xgb, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=1
    )
    grid_xgb.fit(X_train, y_train)

    best_xgb = grid_xgb.best_estimator_
    print(f"✅ Best XGB Params: {grid_xgb.best_params_}")
    print(f"   CV ROC-AUC: {grid_xgb.best_score_:.4f}")
    return best_xgb


def save_model(model, filepath: str):
    """Save trained model using joblib."""
    joblib.dump(model, filepath)
    print(f"💾 Model saved to: {filepath}")


def load_model(filepath: str):
    """Load saved model."""
    model = joblib.load(filepath)
    print(f"📂 Model loaded from: {filepath}")
    return model
