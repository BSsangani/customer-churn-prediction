# src/evaluate_model.py
# ============================================================
# Customer Churn Prediction — Model Evaluation & Visualisation
# Author: Bhavin Sangani
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)


FIGURES_DIR = "reports/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


def evaluate_model(model, X_test, y_test, model_name: str = "Model"):
    """Print classification report and key metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n{'='*50}")
    print(f"📊 {model_name} Evaluation")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Stayed', 'Churned'])}")

    return y_pred, y_prob


def plot_confusion_matrix(model, X_test, y_test, model_name: str = "Model"):
    """Plot and save confusion matrix."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stayed", "Churned"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    save_path = os.path.join(FIGURES_DIR, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"✅ Confusion matrix saved: {save_path}")


def plot_roc_curves(models_dict: dict, X_test, y_test):
    """
    Plot ROC curves for multiple models on same chart.
    models_dict = {"Random Forest": rf_model, "XGBoost": xgb_model}
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2563EB", "#DC2626", "#16A34A", "#D97706"]

    for i, (name, model) in enumerate(models_dict.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=colors[i % len(colors)],
                lw=2, label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC-AUC Curve Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(FIGURES_DIR, "roc_auc_curves.png")
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"✅ ROC-AUC curve saved: {save_path}")


def plot_feature_importance(model, feature_names, model_name: str = "Model", top_n: int = 15):
    """Plot top N feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2563EB" if i == 0 else "#93C5FD" for i in range(top_n)]

    ax.barh(
        [feature_names[i] for i in indices[::-1]],
        importances[indices[::-1]],
        color=colors[::-1],
        edgecolor="white"
    )
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(FIGURES_DIR, f"feature_importance_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"✅ Feature importance plot saved: {save_path}")
