# -*- coding: utf-8 -*-
"""
Streamlit Web Application - Credit Card Default Prediction
CMP 23-21 | Major Project 2023-24

Pages:
    Home              - project intro, objectives, workflow
    Predict Default   - live prediction form
    EDA               - dataset overview and charts
    Model Performance - metrics, comparison, ROC, confusion matrices
    About             - methodology, tech stack, future scope

Run:  streamlit run app/app.py
"""

import os
import sys
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── path setup ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.utils import FIGURES_DIR, load_results, MODEL_DIR, FEATURE_DESCRIPTIONS

DATA_PATH   = os.path.join(BASE_DIR, "data", "default_credit_card.xls")
MODEL_PATH  = os.path.join(MODEL_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")


# ── helpers ────────────────────────────────────────────────────────────────────
def load_img(filename):
    """Return the full path if the figure exists, else None."""
    path = os.path.join(FIGURES_DIR, filename)
    return path if os.path.exists(path) else None


@st.cache_resource
def load_model_scaler():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_dataset():
    return pd.read_excel(DATA_PATH, header=0)


# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-box {
        background: #1F3964; color: white;
        padding: 16px 20px; border-radius: 10px; text-align: center;
    }
    .metric-value { font-size: 28px; font-weight: bold; }
    .metric-label { font-size: 13px; opacity: 0.8; }
    .result-default {
        background: #FF4B4B22; border: 2px solid #FF4B4B;
        border-radius: 10px; padding: 20px; text-align: center;
    }
    .result-no-default {
        background: #21C35422; border: 2px solid #21C354;
        border-radius: 10px; padding: 20px; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("💳 CMP 23-21")
st.sidebar.markdown("**Credit Card Default Prediction**")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "🔮 Predict Default", "📊 EDA",
     "📈 Model Performance", "ℹ️ About"],
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Department of Computer Science**")
st.sidebar.markdown("Major Project — 2023–24")

model_trained = os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)
if model_trained:
    st.sidebar.success("✅ Model loaded")
else:
    st.sidebar.error("⚠️ Model not found\nRun: `python build.py`")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("💳 Credit Card Default Prediction")
    st.markdown("### Using Machine Learning to Identify At-Risk Customers")
    st.markdown("---")

    # metric row
    results  = load_results()
    best     = results.get("best_model", "—")
    auc      = results.get("best_roc_auc", None)
    all_res  = results.get("model_results", [])
    best_acc = next((r["accuracy"] for r in all_res if r["model"] == best), None)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Size",   "30,000 records")
    c2.metric("Features",       "23")
    c3.metric("Best Model",     best)
    c4.metric("Best ROC-AUC",   f"{auc:.4f}" if auc else "—")

    st.markdown("---")

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("Problem Statement")
        st.markdown("""
Credit card default poses a major financial risk for banking institutions.
Predicting which customers are likely to default in the **next month** enables
banks to take proactive measures — adjusting credit limits, offering payment
restructuring, or flagging high-risk accounts for early intervention.

This project builds a **supervised machine learning system** using the UCI
Taiwan Credit Card Default Dataset (**30,000 customers, 23 features**).
        """)

        st.subheader("Objectives")
        objectives = [
            "Analyze and preprocess the credit card dataset",
            "Train four ML classifiers and compare performance",
            "Apply SMOTE to address class imbalance",
            "Select best model using ROC-AUC metric",
            "Deploy as an interactive web application",
        ]
        for i, obj in enumerate(objectives, 1):
            st.markdown(f"**{i}.** {obj}")

    with col_right:
        img = load_img("class_distribution.png")
        if img:
            st.image(img, caption="Class Distribution in Dataset", use_column_width=True)

    st.markdown("---")
    st.subheader("Project Workflow")
    st.code("""
Dataset (30,000 records)
        ↓
Data Loading & Validation
        ↓
Preprocessing  (Drop ID · StandardScaler · 80/20 Stratified Split)
        ↓
SMOTE Oversampling (for XGBoost)
        ↓
Model Training  (Logistic Regression | Decision Tree | Random Forest | XGBoost)
        ↓
Evaluation  (Accuracy · Precision · Recall · F1 · ROC-AUC)
        ↓
Best Model Saved  →  Streamlit Web Application
    """, language="")

    # Results preview
    if all_res:
        st.markdown("---")
        st.subheader("Quick Results Summary")
        df_res = pd.DataFrame(all_res)
        fmt_cols = [c for c in ["accuracy","precision","recall","f1","roc_auc"] if c in df_res.columns]
        disp = df_res.copy()
        for c in fmt_cols:
            disp[c] = disp[c].apply(lambda x: f"{x:.4f}")
        st.dataframe(disp.set_index("model"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Default":
    st.title("🔮 Predict Credit Card Default")
    st.markdown("Fill in the customer details below to get an instant prediction.")
    st.markdown("---")

    if not model_trained:
        st.error("⚠️ Model not found. Run `python build.py` from the project root first.")
        st.stop()

    model, scaler = load_model_scaler()
    results       = load_results()
    feature_names = results.get("feature_names", [
        "LIMIT_BAL","SEX","EDUCATION","MARRIAGE","AGE",
        "PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6",
        "BILL_AMT1","BILL_AMT2","BILL_AMT3","BILL_AMT4","BILL_AMT5","BILL_AMT6",
        "PAY_AMT1","PAY_AMT2","PAY_AMT3","PAY_AMT4","PAY_AMT5","PAY_AMT6",
    ])

    pay_options = {
        "-2: No consumption": -2,
        "-1: Paid duly (on time)": -1,
        "0: Revolving credit": 0,
        "1: Delay 1 month": 1,
        "2: Delay 2 months": 2,
        "3: Delay 3 months": 3,
        "4: Delay 4 months": 4,
        "5: Delay 5 months": 5,
        "6: Delay 6 months": 6,
        "7: Delay 7 months": 7,
        "8: Delay 8 months": 8,
        "9: Delay 9+ months": 9,
    }

    with st.form("prediction_form"):

        # ── Demographics ──────────────────────────────────────────────────────
        st.subheader("👤 Customer Demographics")
        d1, d2, d3, d4, d5 = st.columns(5)
        limit_bal = d1.number_input("Credit Limit (NT$)",
                                    min_value=10000, max_value=1000000,
                                    value=150000, step=10000,
                                    help="Total credit limit in New Taiwan Dollars")
        age       = d2.number_input("Age (years)", min_value=18, max_value=100, value=35)
        sex_lbl   = d3.selectbox("Gender", ["1: Male", "2: Female"])
        edu_lbl   = d4.selectbox("Education",
                       ["1: Graduate school", "2: University",
                        "3: High school", "4: Others"])
        mar_lbl   = d5.selectbox("Marital Status",
                       ["1: Married", "2: Single", "3: Others", "0: Unknown"])

        # ── Repayment Status ──────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("📅 Repayment Status (last 6 months)")
        st.caption(
            "-2 = No consumption · -1 = Paid duly · "
            "0 = Revolving credit · 1–9 = Months of payment delay"
        )
        r1, r2, r3 = st.columns(3)
        pay_0 = r1.selectbox("PAY_0 — Sep 2005 (most recent)", list(pay_options.keys()), index=2)
        pay_2 = r2.selectbox("PAY_2 — Aug 2005", list(pay_options.keys()), index=2)
        pay_3 = r3.selectbox("PAY_3 — Jul 2005", list(pay_options.keys()), index=2)
        r4, r5, r6 = st.columns(3)
        pay_4 = r4.selectbox("PAY_4 — Jun 2005", list(pay_options.keys()), index=2)
        pay_5 = r5.selectbox("PAY_5 — May 2005", list(pay_options.keys()), index=2)
        pay_6 = r6.selectbox("PAY_6 — Apr 2005", list(pay_options.keys()), index=2)

        # ── Bill Amounts ──────────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("🧾 Bill Statement Amounts (NT$)")
        b1, b2, b3 = st.columns(3)
        bill1 = b1.number_input("BILL_AMT1 — Sep 2005", value=50000, step=1000)
        bill2 = b2.number_input("BILL_AMT2 — Aug 2005", value=48000, step=1000)
        bill3 = b3.number_input("BILL_AMT3 — Jul 2005", value=46000, step=1000)
        b4, b5, b6 = st.columns(3)
        bill4 = b4.number_input("BILL_AMT4 — Jun 2005", value=45000, step=1000)
        bill5 = b5.number_input("BILL_AMT5 — May 2005", value=43000, step=1000)
        bill6 = b6.number_input("BILL_AMT6 — Apr 2005", value=40000, step=1000)

        # ── Payment Amounts ───────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("💰 Previous Payment Amounts (NT$)")
        p1, p2, p3 = st.columns(3)
        pay_amt1 = p1.number_input("PAY_AMT1 — Sep 2005", value=2000, step=500, min_value=0)
        pay_amt2 = p2.number_input("PAY_AMT2 — Aug 2005", value=2000, step=500, min_value=0)
        pay_amt3 = p3.number_input("PAY_AMT3 — Jul 2005", value=2000, step=500, min_value=0)
        p4, p5, p6 = st.columns(3)
        pay_amt4 = p4.number_input("PAY_AMT4 — Jun 2005", value=2000, step=500, min_value=0)
        pay_amt5 = p5.number_input("PAY_AMT5 — May 2005", value=2000, step=500, min_value=0)
        pay_amt6 = p6.number_input("PAY_AMT6 — Apr 2005", value=2000, step=500, min_value=0)

        st.markdown("---")
        submitted = st.form_submit_button("🔮 Predict Default Risk", use_container_width=True)

    # ── Prediction result ─────────────────────────────────────────────────────
    if submitted:
        input_data = {
            "LIMIT_BAL": limit_bal,
            "SEX":       int(sex_lbl.split(":")[0]),
            "EDUCATION": int(edu_lbl.split(":")[0]),
            "MARRIAGE":  int(mar_lbl.split(":")[0]),
            "AGE":       age,
            "PAY_0":     pay_options[pay_0],
            "PAY_2":     pay_options[pay_2],
            "PAY_3":     pay_options[pay_3],
            "PAY_4":     pay_options[pay_4],
            "PAY_5":     pay_options[pay_5],
            "PAY_6":     pay_options[pay_6],
            "BILL_AMT1": bill1, "BILL_AMT2": bill2, "BILL_AMT3": bill3,
            "BILL_AMT4": bill4, "BILL_AMT5": bill5, "BILL_AMT6": bill6,
            "PAY_AMT1":  pay_amt1, "PAY_AMT2": pay_amt2, "PAY_AMT3": pay_amt3,
            "PAY_AMT4":  pay_amt4, "PAY_AMT5": pay_amt5, "PAY_AMT6": pay_amt6,
        }

        # Scale and predict
        row       = pd.DataFrame([input_data])[feature_names]
        scaled    = scaler.transform(row)
        scaled_df = pd.DataFrame(scaled, columns=feature_names)
        pred      = int(model.predict(scaled_df)[0])
        prob      = float(model.predict_proba(scaled_df)[0][1]) \
                    if hasattr(model, "predict_proba") else None

        st.markdown("---")
        st.subheader("Prediction Result")

        res_col, gauge_col = st.columns([1, 2])

        with res_col:
            if pred == 1:
                st.error("## ⚠️ DEFAULT")
                st.markdown("This customer is **likely to default** on their next payment.")
            else:
                st.success("## ✅ NO DEFAULT")
                st.markdown("This customer is **likely to pay** their next bill.")

            if prob is not None:
                st.metric("Default Probability", f"{prob*100:.2f}%")
                confidence = "High" if (prob > 0.7 or prob < 0.3) else "Moderate"
                st.metric("Confidence", confidence)

        with gauge_col:
            if prob is not None:
                st.markdown("**Default Risk Gauge**")
                fig, ax = plt.subplots(figsize=(7, 1.4))
                bar_color = "#FF4B4B" if prob > 0.5 else "#21C354"
                ax.barh([0], [prob],       color=bar_color,   height=0.55)
                ax.barh([0], [1 - prob],   left=[prob],
                        color="#E0E0E0", height=0.55)
                ax.set_xlim(0, 1)
                ax.set_yticks([])
                ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
                ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
                ax.axvline(0.5, color="black", linewidth=1.2, linestyle="--", alpha=0.6)
                ax.set_title(f"Default probability: {prob*100:.1f}%", fontsize=12)
                for sp in ["top", "right", "left"]:
                    ax.spines[sp].set_visible(False)
                st.pyplot(fig)
                plt.close(fig)

                # Risk bands explanation
                if prob < 0.2:
                    st.info("🟢 **Low Risk** — Customer shows strong repayment history")
                elif prob < 0.4:
                    st.warning("🟡 **Moderate Risk** — Monitor account")
                elif prob < 0.6:
                    st.warning("🟠 **Elevated Risk** — Consider credit limit review")
                else:
                    st.error("🔴 **High Risk** — Proactive intervention recommended")

        st.markdown("---")
        with st.expander("📋 View Input Summary"):
            inp_df = pd.DataFrame([input_data]).T
            inp_df.columns = ["Value"]
            st.dataframe(inp_df, use_container_width=True)

        st.caption(
            f"Model: **{results.get('best_model','Best Model')}** | "
            f"Features: {len(feature_names)} | "
            f"ROC-AUC: {results.get('best_roc_auc', '—')}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("---")

    try:
        df = load_dataset()
    except Exception as e:
        st.error(f"Could not load dataset: {e}")
        st.stop()

    # Overview metrics
    st.subheader("Dataset Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records",  f"{df.shape[0]:,}")
    c2.metric("Total Features", str(df.shape[1]))
    c3.metric("No Default",     f"{(df['default payment next month']==0).sum():,}")
    c4.metric("Default",        f"{(df['default payment next month']==1).sum():,}")
    c5.metric("Default Rate",   f"{df['default payment next month'].mean()*100:.1f}%")

    # Tabs for organized EDA
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📄 Data Preview", "📊 Charts", "🔥 Correlation", "📋 Feature Info"]
    )

    with tab1:
        st.subheader("First 10 Records")
        st.dataframe(df.head(10), use_container_width=True)
        st.subheader("Summary Statistics")
        st.dataframe(df.describe().T.round(2), use_container_width=True)

    with tab2:
        eda_charts = [
            ("class_distribution.png",            "Class Distribution: Default vs No Default"),
            ("eda_default_rate_by_pay0.png",       "Default Rate by Payment Status (PAY_0)"),
            ("eda_avg_bill_vs_payment.png",        "Average Bill Amount vs Average Payment"),
            ("eda_age_distribution.png",           "Age Distribution by Default Status"),
            ("eda_credit_limit_distribution.png",  "Credit Limit Distribution by Default Status"),
        ]
        for fname, caption in eda_charts:
            img = load_img(fname)
            if img:
                st.image(img, caption=caption, use_column_width=True)
            else:
                st.info(f"Figure not found: {fname} — run `python build.py` to generate")

    with tab3:
        img = load_img("eda_correlation_heatmap.png")
        if img:
            st.image(img, caption="Feature Correlation Heatmap", use_column_width=True)
        else:
            st.info("Heatmap not found — run `python build.py`")

    with tab4:
        st.subheader("Feature Descriptions")
        feat_df = pd.DataFrame(
            [(k, v) for k, v in FEATURE_DESCRIPTIONS.items()],
            columns=["Feature", "Description"]
        )
        st.dataframe(feat_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")
    st.markdown("---")

    results = load_results()
    if not results:
        st.warning("Results not found. Run `python build.py` first.")
        st.stop()

    best_model    = results.get("best_model", "—")
    best_auc      = results.get("best_roc_auc", None)
    model_results = results.get("model_results", [])

    # Best model banner
    st.subheader("Best Model")
    bc1, bc2, bc3 = st.columns(3)
    bc1.success(f"🏆 **{best_model}**")
    if best_auc:
        bc2.metric("ROC-AUC", f"{best_auc:.4f}")
    best_r = next((r for r in model_results if r["model"] == best_model), {})
    if best_r:
        bc3.metric("Accuracy", f"{best_r.get('accuracy',0)*100:.2f}%")

    # Metrics table
    if model_results:
        st.markdown("---")
        st.subheader("All Models — Metrics Table")
        df_res = pd.DataFrame(model_results)
        disp   = df_res.copy()
        for c in [col for col in ["accuracy","precision","recall","f1","roc_auc"]
                  if col in disp.columns]:
            disp[c] = disp[c].apply(lambda x: f"{x:.4f}")
        st.dataframe(disp.set_index("model"), use_container_width=True)

    # Tabs for visualizations
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Comparison", "📈 ROC Curves", "🔲 Confusion Matrices", "🌟 Feature Importance"]
    )

    with tab1:
        img = load_img("model_comparison.png")
        if img:
            st.image(img, caption="Model Performance Comparison", use_column_width=True)

    with tab2:
        img = load_img("roc_curves.png")
        if img:
            st.image(img, caption="ROC Curves — All Models", use_column_width=True)

    with tab3:
        cm_files = [
            ("confusion_matrix_Logistic_Regression.png", "Logistic Regression"),
            ("confusion_matrix_Decision_Tree.png",        "Decision Tree"),
            ("confusion_matrix_Random_Forest.png",        "Random Forest"),
            ("confusion_matrix_XGBoost_plus_SMOTE.png",   "XGBoost + SMOTE"),
        ]
        cols = st.columns(2)
        for i, (fname, label) in enumerate(cm_files):
            img = load_img(fname)
            if img:
                cols[i % 2].image(img, caption=f"Confusion Matrix — {label}",
                                   use_column_width=True)

    with tab4:
        fi_files = [
            ("feature_importance_Random_Forest.png",     "Random Forest"),
            ("feature_importance_Decision_Tree.png",     "Decision Tree"),
            ("feature_importance_XGBoost_plus_SMOTE.png","XGBoost + SMOTE"),
        ]
        for fname, label in fi_files:
            img = load_img(fname)
            if img:
                st.image(img, caption=f"Feature Importance — {label}",
                         use_column_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    st.markdown("---")

    st.subheader("Project Title")
    st.markdown("**Credit Card Default Prediction Using Machine Learning**")
    st.markdown("CMP 23-21 | Department of Computer Science | Major Project 2023–24")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Methodology")
        steps = [
            ("1", "Data Collection",     "UCI Taiwan Credit Card Default Dataset (30,000 customers)"),
            ("2", "Preprocessing",       "Drop ID, StandardScaler (fit on train only), 80/20 stratified split"),
            ("3", "Imbalance Handling",  "SMOTE oversampling for XGBoost training set"),
            ("4", "Model Training",      "Logistic Regression, Decision Tree, Random Forest, XGBoost"),
            ("5", "Evaluation",          "Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC"),
            ("6", "Best Model",          "Selected by ROC-AUC — deployed via Streamlit"),
        ]
        for num, title, detail in steps:
            st.markdown(f"**{num}. {title}**")
            st.caption(detail)

    with col2:
        st.subheader("Technologies Used")
        tech = {
            "Language":          "Python 3.12",
            "Data Processing":   "pandas, NumPy",
            "Machine Learning":  "scikit-learn, XGBoost",
            "Class Imbalance":   "imbalanced-learn (SMOTE)",
            "Visualization":     "matplotlib, seaborn",
            "Web Application":   "Streamlit",
            "Model Persistence": "joblib",
            "Data Format":       "Excel (.xls) via xlrd",
            "Reporting":         "python-pptx, python-docx",
        }
        st.table(pd.DataFrame(list(tech.items()), columns=["Component", "Technology"]))

    st.markdown("---")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Dataset Info")
        st.markdown("""
- **Source:** UCI Machine Learning Repository
- **Country/Year:** Taiwan, 2005
- **Records:** 30,000
- **Features:** 23 (after dropping ID)
- **Target:** `default payment next month`
- **Class balance:** 77.9% No Default / 22.1% Default
- **Missing values:** None
        """)

    with col4:
        st.subheader("Future Scope")
        future = [
            "SHAP explanations for individual predictions",
            "Hyperparameter optimization (GridSearchCV / Optuna)",
            "Engineered features: PAYMENT_RATIO, DELAY_COUNT",
            "Ensemble stacking for improved performance",
            "Cloud deployment (Streamlit Cloud / AWS)",
            "Real-time data pipeline integration",
        ]
        for f in future:
            st.markdown(f"• {f}")

    st.markdown("---")
    st.subheader("Actual Evaluation Results")
    results = load_results()
    if results.get("model_results"):
        df_res = pd.DataFrame(results["model_results"])
        disp   = df_res.copy()
        for c in [col for col in ["accuracy","precision","recall","f1","roc_auc"]
                  if col in disp.columns]:
            disp[c] = disp[c].apply(lambda x: f"{x:.4f}")
        st.dataframe(disp.set_index("model"), use_container_width=True)
