# -*- coding: utf-8 -*-
"""
Streamlit Web Application
Credit Card Default Prediction — SABYASACHI-062-PAPER Implementation

Pages:
  Home             - paper overview, pipeline, paper vs our results
  Predict Default  - live prediction with 31 features (23 original + 8 engineered)
  EDA              - dataset exploration + SMOTE effect
  Model Performance - 7 metrics, ROC, PR-AUC, confusion matrices, feature importance, SHAP
  About            - methodology, tech stack, limitations

Run: streamlit run app/app.py
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.utils import FIGURES_DIR, load_results, MODEL_DIR, FEATURE_DESCRIPTIONS, ENGINEERED_COLS
from src.data_preprocessing import (
    recode_categories, engineer_features, load_scaler,
    PAY_STATUS_COLS, BILL_COLS, PAY_AMT_COLS, TARGET_COL
)

DATA_PATH   = os.path.join(BASE_DIR, "data", "default_credit_card.xls")
MODEL_PATH  = os.path.join(MODEL_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")


# ── helpers ────────────────────────────────────────────────────────────────────
def load_img(filename):
    path = os.path.join(FIGURES_DIR, filename)
    return path if os.path.exists(path) else None


@st.cache_resource
def load_model_scaler():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_dataset():
    df = pd.read_excel(DATA_PATH, header=0)
    if "ID" not in df.columns:
        df = pd.read_excel(DATA_PATH, header=1)
    return df


# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("**Credit Card Default Prediction**")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Predict Default", "EDA",
     "Model Performance", "About"],
)
st.sidebar.markdown("---")
model_ready = os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)
if model_ready:
    st.sidebar.success("Model loaded")
else:
    st.sidebar.error("Model not found\nRun: python build.py")

results = load_results()


# ==============================================================================
# HOME
# ==============================================================================
if page == "Home":
    st.title("Credit Card Default Prediction")
    st.markdown("### Class-Imbalance Handling, Engineered Behavioural Features and Explainable ML")
    st.markdown("---")

    best      = results.get("best_model", "Balanced RF")
    adv_res   = results.get("advanced_results", results.get("model_results", []))
    best_r    = next((r for r in adv_res if r["model"] == best), {})

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dataset",       "30,000 records")
    c2.metric("Features",      "31 (23 + 8 eng.)")
    c3.metric("Models",        "5 advanced")
    c4.metric("Best Model",    best)
    c5.metric("Best F1",       f"{best_r.get('f1', 0):.4f}" if best_r else "-")

    st.markdown("---")

    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.subheader("Experimental Pipeline (Paper Fig. 1)")
        st.code("""
Data (UCI, 30,000 rows)
        |
Preprocessing (recode EDUCATION/MARRIAGE, remove ID)
        |
Feature Engineering (8 behavioural features -> 31 inputs)
        |
Stratified 80/20 Train/Test Split  (seed=42)
        |
Feature Scaling (fit on training partition only)
        |
SMOTE (training data only: 5,309 -> 18,691 defaulters)
        |
5 Advanced Models:
  XGBoost | CatBoost | LightGBM | Balanced RF | TabNet
        |
Evaluation (7 metrics + confusion matrix)
        |
Explainability (SHAP for tree models / TabNet importance)
        """, language="")

    with col_r:
        img = load_img("class_distribution.png")
        if img:
            st.image(img, caption="Class Distribution (22.1% default prevalence)",
                     use_container_width=True)

    st.markdown("---")

    # Paper results table (Table VI)
    st.subheader("Paper Results vs Our Implementation (Table VI)")
    paper_data = [
        {"Model": "XGBoost",     "Acc (paper)": "0.8047", "F1 (paper)": "0.5017",
         "ROC-AUC (paper)": "0.7676", "PR-AUC (paper)": "0.5432"},
        {"Model": "CatBoost",    "Acc (paper)": "0.8103", "F1 (paper)": "0.4991",
         "ROC-AUC (paper)": "0.7730", "PR-AUC (paper)": "0.5577"},
        {"Model": "LightGBM",    "Acc (paper)": "0.8113", "F1 (paper)": "0.4937",
         "ROC-AUC (paper)": "0.7660", "PR-AUC (paper)": "0.5421"},
        {"Model": "Balanced RF", "Acc (paper)": "0.7600", "F1 (paper)": "0.5251",
         "ROC-AUC (paper)": "0.7733", "PR-AUC (paper)": "0.5479"},
        {"Model": "TabNet",      "Acc (paper)": "0.7548", "F1 (paper)": "0.5144",
         "ROC-AUC (paper)": "0.7614", "PR-AUC (paper)": "0.5281"},
    ]
    df_paper = pd.DataFrame(paper_data).set_index("Model")

    # Merge with actual results if available
    if adv_res:
        adv_map = {r["model"]: r for r in adv_res}
        for col in ["accuracy", "f1", "roc_auc", "pr_auc"]:
            label = {"accuracy": "Acc (ours)", "f1": "F1 (ours)",
                     "roc_auc": "ROC-AUC (ours)", "pr_auc": "PR-AUC (ours)"}.get(col)
            df_paper[label] = [
                f"{adv_map.get(m, {}).get(col, '-'):.4f}"
                if adv_map.get(m, {}).get(col) else "-"
                for m in df_paper.index
            ]
    st.dataframe(df_paper, use_container_width=True)
    st.caption("Balanced RF attains highest recall (0.5998), F1 (0.5251), ROC-AUC (0.7733) and balanced accuracy (0.7027) in the paper.")

    # Engineered features
    st.markdown("---")
    st.subheader("8 Engineered Behavioural Features (Table II)")
    eng_data = {
        "Feature":     ["AVG_BILL", "AVG_PAYMENT", "PAYMENT_RATIO", "UTIL_RATIO",
                        "MAX_DELAY", "DELAY_COUNT", "TOTAL_BILL_AMT", "TOTAL_PAY_AMT"],
        "Formula":     ["(1/6)*sum(BILL_AMT1..6)", "(1/6)*sum(PAY_AMT1..6)",
                        "AVG_PAYMENT/(|AVG_BILL|+1)", "AVG_BILL/(LIMIT_BAL+1)",
                        "max(PAY_0,PAY_2..PAY_6)", "count(PAY_x > 0)",
                        "sum(BILL_AMT1..6)", "sum(PAY_AMT1..6)"],
        "Rationale":   ["Smoothed billing trend", "Smoothed payment trend",
                        "Repayment capacity proxy", "Credit utilisation proxy",
                        "Worst delay in window", "Persistence of delay",
                        "Total debt exposure", "Total repayment amount"],
    }
    st.dataframe(pd.DataFrame(eng_data).set_index("Feature"), use_container_width=True)


# ==============================================================================
# PREDICT DEFAULT
# ==============================================================================
elif page == "Predict Default":
    st.title("Predict Credit Card Default")
    st.markdown("Inputs use all **31 features** (23 original + 8 auto-computed behavioural features).")
    st.markdown("---")

    if not model_ready:
        st.error("Model not found. Run `python build.py` first.")
        st.stop()

    model, scaler = load_model_scaler()
    feature_names = results.get("feature_names", [])
    if not feature_names:
        st.error("Feature names not found in results. Re-run build.py.")
        st.stop()

    pay_opts = {
        "-2: No consumption": -2, "-1: Paid duly (on time)": -1,
        "0: Revolving credit": 0, "1: Delay 1 month": 1,
        "2: Delay 2 months": 2,  "3: Delay 3 months": 3,
        "4: Delay 4 months": 4,  "5: Delay 5 months": 5,
        "6: Delay 6 months": 6,  "7: Delay 7 months": 7,
        "8: Delay 8 months": 8,  "9: Delay 9+ months": 9,
    }

    with st.form("predict_form"):
        # Demographics
        st.subheader("Customer Demographics")
        d1, d2, d3, d4, d5 = st.columns(5)
        limit_bal = d1.number_input("Credit Limit (NT$)", 10000, 1000000, 150000, 10000)
        age       = d2.number_input("Age (years)", 18, 100, 35)
        sex_lbl   = d3.selectbox("Gender", ["1: Male", "2: Female"])
        edu_lbl   = d4.selectbox("Education",
                      ["1: Graduate school", "2: University", "3: High school", "4: Others"])
        mar_lbl   = d5.selectbox("Marital Status",
                      ["1: Married", "2: Single", "3: Others"])

        # Repayment status
        st.markdown("---")
        st.subheader("Repayment Status (last 6 months)")
        st.caption("-2=No consumption  |  -1=Paid duly  |  0=Revolving credit  |  1-9=Months delayed")
        r1, r2, r3 = st.columns(3)
        pay_0 = r1.selectbox("PAY_0 — Sep 2005 (most recent)", list(pay_opts.keys()), index=2)
        pay_2 = r2.selectbox("PAY_2 — Aug 2005", list(pay_opts.keys()), index=2)
        pay_3 = r3.selectbox("PAY_3 — Jul 2005", list(pay_opts.keys()), index=2)
        r4, r5, r6 = st.columns(3)
        pay_4 = r4.selectbox("PAY_4 — Jun 2005", list(pay_opts.keys()), index=2)
        pay_5 = r5.selectbox("PAY_5 — May 2005", list(pay_opts.keys()), index=2)
        pay_6 = r6.selectbox("PAY_6 — Apr 2005", list(pay_opts.keys()), index=2)

        # Bill amounts
        st.markdown("---")
        st.subheader("Bill Statement Amounts (NT$)")
        b1, b2, b3 = st.columns(3)
        bill1 = b1.number_input("BILL_AMT1 — Sep", value=50000, step=1000)
        bill2 = b2.number_input("BILL_AMT2 — Aug", value=48000, step=1000)
        bill3 = b3.number_input("BILL_AMT3 — Jul", value=46000, step=1000)
        b4, b5, b6 = st.columns(3)
        bill4 = b4.number_input("BILL_AMT4 — Jun", value=45000, step=1000)
        bill5 = b5.number_input("BILL_AMT5 — May", value=43000, step=1000)
        bill6 = b6.number_input("BILL_AMT6 — Apr", value=40000, step=1000)

        # Payment amounts
        st.markdown("---")
        st.subheader("Previous Payment Amounts (NT$)")
        p1, p2, p3 = st.columns(3)
        pay_amt1 = p1.number_input("PAY_AMT1 — Sep", value=2000, step=500, min_value=0)
        pay_amt2 = p2.number_input("PAY_AMT2 — Aug", value=2000, step=500, min_value=0)
        pay_amt3 = p3.number_input("PAY_AMT3 — Jul", value=2000, step=500, min_value=0)
        p4, p5, p6 = st.columns(3)
        pay_amt4 = p4.number_input("PAY_AMT4 — Jun", value=2000, step=500, min_value=0)
        pay_amt5 = p5.number_input("PAY_AMT5 — May", value=2000, step=500, min_value=0)
        pay_amt6 = p6.number_input("PAY_AMT6 — Apr", value=2000, step=500, min_value=0)

        st.markdown("---")
        submitted = st.form_submit_button("Predict Default Risk", use_container_width=True)

    if submitted:
        # Build raw input dict (23 original features)
        raw = {
            "LIMIT_BAL": limit_bal,
            "SEX":       int(sex_lbl.split(":")[0]),
            "EDUCATION": int(edu_lbl.split(":")[0]),
            "MARRIAGE":  int(mar_lbl.split(":")[0]),
            "AGE":       age,
            "PAY_0": pay_opts[pay_0], "PAY_2": pay_opts[pay_2], "PAY_3": pay_opts[pay_3],
            "PAY_4": pay_opts[pay_4], "PAY_5": pay_opts[pay_5], "PAY_6": pay_opts[pay_6],
            "BILL_AMT1": bill1, "BILL_AMT2": bill2, "BILL_AMT3": bill3,
            "BILL_AMT4": bill4, "BILL_AMT5": bill5, "BILL_AMT6": bill6,
            "PAY_AMT1": pay_amt1, "PAY_AMT2": pay_amt2, "PAY_AMT3": pay_amt3,
            "PAY_AMT4": pay_amt4, "PAY_AMT5": pay_amt5, "PAY_AMT6": pay_amt6,
            TARGET_COL: 0,  # placeholder for engineer_features call
        }
        # Apply recoding + engineer 8 features
        row_df = pd.DataFrame([raw])
        row_df = recode_categories(row_df)
        row_df = engineer_features(row_df)
        row_df = row_df.drop(columns=[TARGET_COL, "ID"], errors="ignore")
        row_df = row_df[feature_names]  # enforce exact feature order

        scaled    = scaler.transform(row_df)
        scaled_df = pd.DataFrame(scaled, columns=feature_names)

        pred = int(model.predict(scaled_df)[0])
        prob = float(model.predict_proba(scaled_df)[0][1]) \
               if hasattr(model, "predict_proba") else None

        # Results
        st.markdown("---")
        st.subheader("Prediction Result")
        res_col, gauge_col = st.columns([1, 2])
        with res_col:
            if pred == 1:
                st.error("## DEFAULT")
                st.markdown("This customer is **likely to default** on their next payment.")
            else:
                st.success("## NO DEFAULT")
                st.markdown("This customer is **likely to pay** their next bill.")
            if prob is not None:
                st.metric("Default Probability", f"{prob*100:.2f}%")
                conf = "High" if (prob > 0.7 or prob < 0.3) else "Moderate"
                st.metric("Confidence", conf)

        with gauge_col:
            if prob is not None:
                st.markdown("**Default Risk Gauge**")
                fig, ax = plt.subplots(figsize=(7, 1.4))
                col_bar = "#FF4B4B" if prob > 0.5 else "#21C354"
                ax.barh([0], [prob],       color=col_bar,   height=0.55)
                ax.barh([0], [1 - prob],   left=[prob], color="#E0E0E0", height=0.55)
                ax.set_xlim(0, 1); ax.set_yticks([])
                ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
                ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
                ax.axvline(0.5, color="black", lw=1.2, linestyle="--", alpha=0.6)
                ax.set_title(f"Default probability: {prob*100:.1f}%", fontsize=11)
                for sp in ["top", "right", "left"]:
                    ax.spines[sp].set_visible(False)
                st.pyplot(fig); plt.close(fig)
                # Risk band
                if prob < 0.2:
                    st.info("Low Risk — strong repayment history")
                elif prob < 0.4:
                    st.warning("Moderate Risk — monitor account")
                elif prob < 0.6:
                    st.warning("Elevated Risk — consider credit limit review")
                else:
                    st.error("High Risk — proactive intervention recommended")

        # Show computed engineered features
        st.markdown("---")
        with st.expander("View Auto-Computed Behavioural Features"):
            eng_vals = {f: round(float(row_df[f].iloc[0]), 4) for f in ENGINEERED_COLS
                        if f in row_df.columns}
            eng_df = pd.DataFrame.from_dict(eng_vals, orient="index", columns=["Value"])
            eng_df["Description"] = [FEATURE_DESCRIPTIONS.get(f, "") for f in eng_df.index]
            st.dataframe(eng_df, use_container_width=True)

        st.caption(f"Model: {results.get('best_model', 'Best Model')} | "
                   f"Features used: {len(feature_names)} (23 original + 8 engineered)")


# ==============================================================================
# EDA
# ==============================================================================
elif page == "EDA":
    st.title("Exploratory Data Analysis")
    st.markdown("---")
    try:
        df = load_dataset()
    except Exception as e:
        st.error(f"Could not load dataset: {e}"); st.stop()

    # Metrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records",  f"{df.shape[0]:,}")
    c2.metric("Original Cols",  str(df.shape[1]))
    c3.metric("No Default",     f"{(df[TARGET_COL]==0).sum():,}")
    c4.metric("Default",        f"{(df[TARGET_COL]==1).sum():,}")
    c5.metric("Default Rate",   f"{df[TARGET_COL].mean()*100:.1f}%")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Data Preview", "Charts", "SMOTE Effect", "Correlation", "Feature Info"]
    )

    with tab1:
        st.subheader("First 10 Records")
        st.dataframe(df.head(10), use_container_width=True)
        st.subheader("Summary Statistics")
        st.dataframe(df.describe().T.round(2), use_container_width=True)

    with tab2:
        for fname, cap in [
            ("class_distribution.png",          "Class Distribution"),
            ("eda_default_rate_by_pay0.png",     "Default Rate by PAY_0 (Fig. 3 of paper)"),
            ("eda_avg_bill_vs_payment.png",      "Average Bill vs Payment"),
            ("eda_age_distribution.png",         "Age Distribution by Default"),
            ("eda_credit_limit_distribution.png","Credit Limit Distribution by Default"),
        ]:
            img = load_img(fname)
            if img:
                st.image(img, caption=cap, use_column_width=True)

    with tab3:
        st.subheader("Effect of SMOTE on Training Partition (Fig. 5 of paper)")
        st.markdown("""
**Before SMOTE:** No Default = 18,691  |  Default = 5,309 (22.1%)
**After SMOTE:**  No Default = 18,691  |  Default = 18,691 (50%)
SMOTE applied **only to the training partition** — test set retains the natural 22.1% prevalence.
        """)
        img = load_img("eda_smote_effect.png")
        if img:
            st.image(img, caption="SMOTE Effect", use_column_width=True)

    with tab4:
        img = load_img("eda_correlation_heatmap.png")
        if img:
            st.image(img, caption="Correlation Heatmap (31 features)", use_column_width=True)

    with tab5:
        st.subheader("Feature Descriptions (31 features)")
        feat_df = pd.DataFrame(
            [(k, "Engineered" if k in ENGINEERED_COLS else "Original", v)
             for k, v in FEATURE_DESCRIPTIONS.items()],
            columns=["Feature", "Type", "Description"]
        )
        st.dataframe(feat_df, use_container_width=True, hide_index=True)


# ==============================================================================
# MODEL PERFORMANCE
# ==============================================================================
elif page == "Model Performance":
    st.title("Model Performance")
    st.markdown("---")

    if not results:
        st.warning("Results not found. Run `python build.py` first."); st.stop()

    best_model    = results.get("best_model", "-")
    adv_results   = results.get("advanced_results", results.get("model_results", []))
    base_results  = results.get("baseline_results", [])

    # Best model banner
    st.subheader("Best Model (by F1-Score)")
    b1, b2, b3, b4 = st.columns(4)
    b1.success(f"**{best_model}**")
    best_r = next((r for r in adv_results if r["model"] == best_model), {})
    if best_r:
        b2.metric("F1-Score",        f"{best_r.get('f1', 0):.4f}")
        b3.metric("ROC-AUC",         f"{best_r.get('roc_auc', 0):.4f}")
        b4.metric("Recall",          f"{best_r.get('recall', 0):.4f}")

    tabs = st.tabs([
        "7-Metric Table", "Comparison Chart", "ROC Curves",
        "PR Curves", "Confusion Matrices",
        "Feature Importance", "SHAP", "Baseline vs Advanced"
    ])

    # Tab 0 — metrics table
    with tabs[0]:
        st.subheader("Advanced Models — All 7 Metrics (Table VI of paper)")
        if adv_results:
            df_adv = pd.DataFrame(adv_results)
            disp   = df_adv.copy()
            for c in [col for col in ["accuracy","precision","recall","f1",
                                       "roc_auc","pr_auc","balanced_accuracy"]
                      if col in disp.columns]:
                disp[c] = disp[c].apply(lambda x: f"{x:.4f}")
            st.dataframe(disp.set_index("model"), use_container_width=True)
            st.caption("No single model dominates every metric. "
                       "Balanced RF: highest recall/F1/ROC-AUC/balanced accuracy. "
                       "LightGBM: highest accuracy/precision. "
                       "CatBoost: highest PR-AUC.")

        if base_results:
            st.subheader("Baseline Models (Table VIII of paper)")
            df_base = pd.DataFrame(base_results)
            disp_b  = df_base.copy()
            for c in [col for col in ["accuracy","precision","recall","f1","roc_auc"]
                      if col in disp_b.columns]:
                disp_b[c] = disp_b[c].apply(lambda x: f"{x:.4f}")
            st.dataframe(disp_b.set_index("model"), use_container_width=True)

    # Tab 1 — comparison chart
    with tabs[1]:
        img = load_img("model_comparison.png")
        if img:
            st.image(img, caption="Advanced Model Comparison — All 7 Metrics (Fig. 6 of paper)",
                     use_container_width=True)

    # Tab 2 — ROC
    with tabs[2]:
        img = load_img("roc_curves.png")
        if img:
            st.image(img, caption="ROC Curves — All Advanced Models (Fig. 8 of paper)",
                     use_container_width=True)
        st.caption("ROC-AUC range: 0.7614 (TabNet) to 0.7733 (Balanced RF) — narrow 0.012 band.")

    # Tab 3 — PR curves
    with tabs[3]:
        img = load_img("pr_curves.png")
        if img:
            st.image(img, caption="Precision-Recall Curves (Fig. 9 of paper)",
                     use_container_width=True)
        st.caption("PR-AUC is more informative than ROC-AUC when positives are rare (22.1% here). "
                   "No-skill baseline = 0.221.")

    # Tab 4 — confusion matrices
    with tabs[4]:
        st.subheader("Confusion Matrices — All Advanced Models (Fig. 7 of paper)")
        st.markdown("""
**Paper exact counts (Table VII):**
| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| XGBoost | 4238 | 435 | 737 | 590 |
| CatBoost | 4295 | 378 | 760 | 567 |
| LightGBM | 4316 | 357 | 775 | 552 |
| Balanced RF | 3764 | 909 | 531 | 796 |
| TabNet | 3750 | 923 | 548 | 779 |
        """)
        cm_models = ["XGBoost", "CatBoost", "LightGBM", "Balanced_RF", "TabNet"]
        cols = st.columns(2)
        for i, name in enumerate(cm_models):
            fname = f"confusion_matrix_{name}.png"
            img   = load_img(fname)
            if img:
                cols[i % 2].image(img, caption=f"Confusion Matrix — {name.replace('_', ' ')}",
                                   use_container_width=True)

    # Tab 5 — feature importance
    with tabs[5]:
        st.subheader("Feature Importances (engineered features highlighted in orange)")
        for name in ["XGBoost", "CatBoost", "LightGBM", "Balanced_RF"]:
            fname = f"feature_importance_{name}.png"
            img   = load_img(fname)
            if img:
                st.image(img, caption=f"Feature Importance — {name.replace('_', ' ')}",
                         use_container_width=True)
        # TabNet separate
        img = load_img("tabnet_feature_importance.png")
        if img:
            st.image(img, caption="TabNet Native Attention-Mask Importance (Fig. 13 of paper)",
                     use_container_width=True)
            st.caption("PAY_0 (0.187) + MAX_DELAY (0.155) + DELAY_COUNT (0.147) = 49% of total mass. "
                       "6 engineered features together account for ~43%.")

    # Tab 6 — SHAP
    with tabs[6]:
        st.subheader("SHAP Explainability (Fig. 11/12 of paper)")
        st.markdown("""
**SHAP TreeExplainer** is applied to XGBoost, CatBoost, LightGBM and Balanced RF.
For TabNet, native attention-mask importance is used instead (see Feature Importance tab).
SHAP values and TabNet importance are **not numerically comparable** (Section IV-J of paper).
        """)
        for name in ["XGBoost", "CatBoost", "LightGBM", "Balanced_RF"]:
            fname = f"shap_summary_{name}.png"
            img   = load_img(fname)
            if img:
                st.image(img, caption=f"SHAP Summary — {name.replace('_', ' ')}",
                         use_container_width=True)
            else:
                st.info(f"SHAP plot for {name} not found. "
                        f"Install `shap` and re-run build.py.")

    # Tab 7 — baseline vs advanced
    with tabs[7]:
        img = load_img("baseline_vs_advanced.png")
        if img:
            st.image(img, caption="Baseline vs Advanced Models (Fig. 10 of paper)",
                     use_container_width=True)
        st.caption("Every advanced model exceeds every baseline in recall and F1-score. "
                   "Higher recall comes at the cost of lower accuracy and precision.")


# ==============================================================================
# ABOUT
# ==============================================================================
elif page == "About":
    st.title("About This Project")
    st.markdown("---")

    st.subheader("Paper")
    st.markdown("""
**Credit Card Default Prediction with Class-Imbalance Handling,
Engineered Behavioural Features and Explainable Machine Learning:
A Comparative Study of Boosting, Balanced Bagging and TabNet**

Sabyasachi Palita, Sarmistha Nayak, Pratyusha Priyalin Biswal,
Subhalaxmi Amanta | Dept. of CSE, C.V. Raman Global University
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Contributions (Section III)")
        st.markdown("""
1. **Leakage-aware pipeline** — SMOTE applied only to the training partition
2. **8 engineered behavioural features** — AVG_BILL, AVG_PAYMENT, PAYMENT_RATIO,
   UTIL_RATIO, MAX_DELAY, DELAY_COUNT, TOTAL_BILL_AMT, TOTAL_PAY_AMT
3. **Five-model comparison** — XGBoost, CatBoost, LightGBM, Balanced RF, TabNet
4. **Seven-metric evaluation** — accuracy, precision, recall, F1, ROC-AUC, PR-AUC, balanced accuracy
5. **Explainability** — SHAP TreeExplainer for tree models; TabNet native importance
        """)

    with col2:
        st.subheader("Technologies")
        tech = {
            "Language":      "Python 3.12",
            "Core ML":       "scikit-learn, XGBoost, CatBoost, LightGBM",
            "Imbalance":     "imbalanced-learn (SMOTE, Balanced RF)",
            "Deep Learning": "pytorch-tabnet",
            "Explainability":"shap",
            "Visualisation": "matplotlib, seaborn",
            "Web App":       "Streamlit",
            "Persistence":   "joblib",
            "Reporting":     "python-pptx, python-docx",
        }
        st.table(pd.DataFrame(list(tech.items()), columns=["Component", "Technology"]))

    st.subheader("Disclosed Limitations (Section VIII of paper)")
    limits = [
        "Single stratified train-test split; no statistical significance testing.",
        "No systematic hyperparameter search; models are configured, not tuned.",
        "No SMOTE ablation — marginal effect of SMOTE cannot be isolated from model choice.",
        "No engineered-feature ablation — marginal contribution of the 8 features not directly measured.",
        "TabNet early stopping used the test partition (not a held-out validation split) — "
        "its reported metrics may be optimistically biased.",
        "Balanced RF trained on already SMOTE-balanced data — double balancing, not an intentional design.",
        "SHAP values and TabNet importance describe model associations, not causal relationships.",
        "Results from a single issuer over a 6-month window in 2005 — may not generalise.",
    ]
    for i, lim in enumerate(limits, 1):
        st.markdown(f"**{i}.** {lim}")

    st.subheader("Research Questions (Section I)")
    rqs = {
        "RQ1": "How does SMOTE-based class balancing relate to the ability of models to identify defaulters?",
        "RQ2": "How do the 5 models compare across all 7 metrics?",
        "RQ3": "Which engineered and raw features are most strongly associated with predictions?",
        "RQ4": "What trade-off arises between overall accuracy and default detection under class imbalance?",
    }
    for rq, q in rqs.items():
        st.markdown(f"**{rq}:** {q}")
