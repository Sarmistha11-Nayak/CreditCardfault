# -*- coding: utf-8 -*-
"""
data_preprocessing.py
=====================
Leakage-aware preprocessing pipeline matching SABYASACHI-062-PAPER exactly.

Pipeline steps (Table V of paper):
  1. Load UCI data (30,000 x 25); remove ID column
  2. Recode EDUCATION {0,5,6} -> 4  |  MARRIAGE {0} -> 3
  3. Engineer 8 behavioural features  ->  31 model inputs
  4. Stratified 80/20 split (seed=42)
  5. Feature scaling (fit on training partition only)
  6. SMOTE on training partition only

Engineered features (Table II of paper):
  AVG_BILL        = mean of 6 bill amounts
  AVG_PAYMENT     = mean of 6 payment amounts
  PAYMENT_RATIO   = AVG_PAYMENT / (|AVG_BILL| + 1)
  UTIL_RATIO      = AVG_BILL    / (LIMIT_BAL + 1)
  MAX_DELAY       = max of PAY_0, PAY_2..PAY_6
  DELAY_COUNT     = count of PAY_x > 0
  TOTAL_BILL_AMT  = sum of 6 bill amounts
  TOTAL_PAY_AMT   = sum of 6 payment amounts
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "default_credit_card.xls")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# Column name groups
PAY_STATUS_COLS  = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS        = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
                    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
PAY_AMT_COLS     = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
                    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
TARGET_COL       = "default payment next month"

ENGINEERED_COLS  = ["AVG_BILL", "AVG_PAYMENT", "PAYMENT_RATIO",
                    "UTIL_RATIO", "MAX_DELAY", "DELAY_COUNT",
                    "TOTAL_BILL_AMT", "TOTAL_PAY_AMT"]


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load raw dataset. Tries header=0 first (project copy), falls back to header=1."""
    df = pd.read_excel(path, header=0)
    if "ID" not in df.columns:
        df = pd.read_excel(path, header=1)
    return df


def recode_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recode undocumented categorical codes (Section IV-B of paper):
      EDUCATION {0, 5, 6}  ->  4  ('others')
      MARRIAGE  {0}        ->  3  ('others')
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"]  = df["MARRIAGE"].replace({0: 3})
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append 8 behavioural features derived from bill, payment and
    repayment-status histories (Table II / Section IV-C of paper).

    Formulae:
        AVG_BILL       = (1/6) * sum(BILL_AMT1..6)          eq.(1)
        AVG_PAYMENT    = (1/6) * sum(PAY_AMT1..6)           eq.(2)
        PAYMENT_RATIO  = AVG_PAYMENT / (|AVG_BILL| + 1)     eq.(3)
        UTIL_RATIO     = AVG_BILL    / (LIMIT_BAL + 1)      eq.(4)
        MAX_DELAY      = max(PAY_0, PAY_2..PAY_6)           eq.(5)
        DELAY_COUNT    = sum(1[PAY_x > 0])                  eq.(6)
        TOTAL_BILL_AMT = sum(BILL_AMT1..6)                  eq.(7)
        TOTAL_PAY_AMT  = sum(PAY_AMT1..6)                   eq.(8)
    """
    df = df.copy()
    df["AVG_BILL"]       = df[BILL_COLS].mean(axis=1)
    df["AVG_PAYMENT"]    = df[PAY_AMT_COLS].mean(axis=1)
    df["PAYMENT_RATIO"]  = df["AVG_PAYMENT"] / (df["AVG_BILL"].abs() + 1)
    df["UTIL_RATIO"]     = df["AVG_BILL"]    / (df["LIMIT_BAL"] + 1)
    df["MAX_DELAY"]      = df[PAY_STATUS_COLS].max(axis=1)
    df["DELAY_COUNT"]    = (df[PAY_STATUS_COLS] > 0).sum(axis=1)
    df["TOTAL_BILL_AMT"] = df[BILL_COLS].sum(axis=1)
    df["TOTAL_PAY_AMT"]  = df[PAY_AMT_COLS].sum(axis=1)
    return df


def validate_data(df: pd.DataFrame) -> None:
    """Basic sanity checks."""
    assert df.shape[0] > 0, "Dataset is empty"
    assert TARGET_COL in df.columns, f"Missing target column: {TARGET_COL}"
    nulls = df.isnull().sum().sum()
    print(f"[validate] shape={df.shape}  nulls={nulls}")


def preprocess(df: pd.DataFrame):
    """
    Full leakage-aware pipeline:
      1. Recode EDUCATION / MARRIAGE
      2. Engineer 8 features  (31 model inputs total)
      3. Remove ID + separate target
      4. Stratified 80/20 split  (random_state=42)
      5. StandardScaler: fit on train, transform both  (no leakage)
      6. SMOTE: applied only to training partition

    Returns
    -------
    X_train_sm, X_test, y_train_sm, y_test,
    X_train_scaled, feature_names
    (X_train_scaled = pre-SMOTE scaled train, kept for baseline models)
    """
    # Steps 1 & 2
    df = recode_categories(df)
    df = engineer_features(df)

    # Drop ID
    df = df.drop(columns=["ID"], errors="ignore")

    # Separate features / target
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    feature_names = list(X.columns)          # 31 features

    print(f"[preprocess] Features: {len(feature_names)}")
    print(f"[preprocess] Original features: 23  |  Engineered: 8  |  Total: {len(feature_names)}")

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[preprocess] Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"[preprocess] Train pre-SMOTE: {y_train.value_counts().to_dict()}")
    print(f"[preprocess] Test:            {y_test.value_counts().to_dict()}")

    # Feature scaling — fit ONLY on training data
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_names
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=feature_names
    )

    # Persist scaler
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[preprocess] Scaler saved -> {SCALER_PATH}")

    # SMOTE — applied only to training partition
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)
    X_train_sm = pd.DataFrame(X_train_sm, columns=feature_names)
    print(f"[preprocess] Train post-SMOTE: {pd.Series(y_train_sm).value_counts().to_dict()}")
    print(f"[preprocess] Test (unchanged): {y_test.value_counts().to_dict()}")

    return X_train_sm, X_test_scaled, y_train_sm, y_test, X_train_scaled, feature_names


def load_scaler():
    return joblib.load(SCALER_PATH)


if __name__ == "__main__":
    df = load_data()
    validate_data(df)
    X_sm, X_te, y_sm, y_te, X_tr, feats = preprocess(df)
    print("\nFeature list:")
    for i, f in enumerate(feats, 1):
        tag = " (engineered)" if f in ENGINEERED_COLS else ""
        print(f"  {i:2d}. {f}{tag}")
