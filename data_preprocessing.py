# src/data_preprocessing.py
# ============================================================
# Customer Churn Prediction — Data Preprocessing
# Author: Bhavin Sangani
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV dataset."""
    df = pd.read_csv(filepath)
    print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the Telco Churn dataset:
    - Drop customerID
    - Fix TotalCharges dtype
    - Handle missing values
    """
    df = df.copy()

    # Drop irrelevant column
    df.drop(columns=["customerID"], inplace=True, errors="ignore")

    # Fix TotalCharges — it may be stored as string with spaces
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Fill NaN in TotalCharges with median
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    print(f"✅ Data cleaned. Missing values: {df.isnull().sum().sum()}")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables:
    - Binary columns → 0/1
    - Multi-class columns → LabelEncoder
    - Target (Churn) → 0/1
    """
    df = df.copy()

    # Binary yes/no columns
    binary_cols = [
        "Partner", "Dependents", "PhoneService", "PaperlessBilling",
        "Churn", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]

    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0, "No phone service": 0, "No internet service": 0})

    # Gender encoding
    if "gender" in df.columns:
        df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

    # Multi-class columns → LabelEncoder
    le = LabelEncoder()
    multi_cols = ["InternetService", "Contract", "PaymentMethod"]
    for col in multi_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    print("✅ Encoding complete.")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features:
    - AvgMonthlyCharges = TotalCharges / tenure
    - IsLongTermCustomer = tenure > 24 months
    """
    df = df.copy()

    df["AvgMonthlyCharges"] = df.apply(
        lambda row: row["TotalCharges"] / row["tenure"] if row["tenure"] > 0 else 0,
        axis=1
    )
    df["IsLongTermCustomer"] = (df["tenure"] > 24).astype(int)

    print("✅ Feature engineering done. New features: AvgMonthlyCharges, IsLongTermCustomer")
    return df


def split_and_resample(df: pd.DataFrame, target: str = "Churn", test_size: float = 0.2):
    """
    Split into train/test and apply SMOTE to handle class imbalance.
    Returns: X_train, X_test, y_train, y_test (scaled)
    """
    X = df.drop(columns=[target])
    y = df[target]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    # SMOTE — fix class imbalance on training set
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print(f"✅ Train size (after SMOTE): {X_train_res.shape[0]} | Test size: {X_test.shape[0]}")
    print(f"   Churn distribution after SMOTE: {pd.Series(y_train_res).value_counts().to_dict()}")

    return X_train_res, X_test, y_train_res, y_test, scaler
