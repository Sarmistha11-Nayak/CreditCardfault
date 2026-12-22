# -*- coding: utf-8 -*-
"""Shared utilities — paths, save/load helpers, feature metadata."""

import os
import json
import numpy as np
import pandas as pd

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR  = os.path.join(BASE_DIR, "outputs", "figures")
RESULTS_DIR  = os.path.join(BASE_DIR, "outputs", "results")
MODEL_DIR    = os.path.join(BASE_DIR, "models")
RESULTS_JSON = os.path.join(RESULTS_DIR, "model_results.json")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,   exist_ok=True)


def save_figure(fig, filename: str) -> str:
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[save_figure] {filename}")
    return path


def save_results(results: dict, path: str = RESULTS_JSON) -> None:
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[save_results] {path}")


def load_results(path: str = RESULTS_JSON) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ── Feature metadata ──────────────────────────────────────────────────────────

ENGINEERED_COLS = [
    "AVG_BILL", "AVG_PAYMENT", "PAYMENT_RATIO", "UTIL_RATIO",
    "MAX_DELAY", "DELAY_COUNT", "TOTAL_BILL_AMT", "TOTAL_PAY_AMT",
]

FEATURE_DESCRIPTIONS = {
    # Original features
    "LIMIT_BAL":       "Credit limit (NT dollar)",
    "SEX":             "Gender (1=Male, 2=Female)",
    "EDUCATION":       "Education (1=Grad, 2=Uni, 3=HS, 4=Other)",
    "MARRIAGE":        "Marital status (1=Married, 2=Single, 3=Other)",
    "AGE":             "Age in years",
    "PAY_0":           "Repayment status — September 2005",
    "PAY_2":           "Repayment status — August 2005",
    "PAY_3":           "Repayment status — July 2005",
    "PAY_4":           "Repayment status — June 2005",
    "PAY_5":           "Repayment status — May 2005",
    "PAY_6":           "Repayment status — April 2005",
    "BILL_AMT1":       "Bill statement — Sep 2005 (NT$)",
    "BILL_AMT2":       "Bill statement — Aug 2005 (NT$)",
    "BILL_AMT3":       "Bill statement — Jul 2005 (NT$)",
    "BILL_AMT4":       "Bill statement — Jun 2005 (NT$)",
    "BILL_AMT5":       "Bill statement — May 2005 (NT$)",
    "BILL_AMT6":       "Bill statement — Apr 2005 (NT$)",
    "PAY_AMT1":        "Payment amount — Sep 2005 (NT$)",
    "PAY_AMT2":        "Payment amount — Aug 2005 (NT$)",
    "PAY_AMT3":        "Payment amount — Jul 2005 (NT$)",
    "PAY_AMT4":        "Payment amount — Jun 2005 (NT$)",
    "PAY_AMT5":        "Payment amount — May 2005 (NT$)",
    "PAY_AMT6":        "Payment amount — Apr 2005 (NT$)",
    # Engineered features (Table II of paper)
    "AVG_BILL":        "[Engineered] Mean of 6 monthly bill amounts",
    "AVG_PAYMENT":     "[Engineered] Mean of 6 monthly payment amounts",
    "PAYMENT_RATIO":   "[Engineered] AVG_PAYMENT / (|AVG_BILL| + 1) — repayment capacity",
    "UTIL_RATIO":      "[Engineered] AVG_BILL / (LIMIT_BAL + 1) — credit utilisation",
    "MAX_DELAY":       "[Engineered] Max repayment delay across 6 months",
    "DELAY_COUNT":     "[Engineered] Count of months with payment delay > 0",
    "TOTAL_BILL_AMT":  "[Engineered] Sum of 6 monthly bill amounts",
    "TOTAL_PAY_AMT":   "[Engineered] Sum of 6 monthly payment amounts",
}
