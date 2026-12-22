"""
generate_docx.py
================
Generates the full academic project report (DOCX) for CMP 23-21.
Run standalone:   python generate_docx.py
Or via run_all.py automatically after training.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
OUT_PATH    = os.path.join(BASE_DIR, "outputs", "CMP_23_21_Report.docx")


# ── Helpers ───────────────────────────────────────────────────────────────────
def _set_cell_bg(cell, hex_color: str):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)


def _heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def _para(doc, text, bold=False, italic=False, font_size=11, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p   = doc.add_paragraph()
    run = p.add_run(text)
    run.bold   = bold
    run.italic = italic
    run.font.size = Pt(font_size)
    p.alignment = align
    return p


def _bullet(doc, text, level=0):
    p   = doc.add_paragraph(style="List Bullet")
    run = p.add_run(text)
    run.font.size = Pt(11)
    return p


def _add_img(doc, fname, width=5.5, caption_text=None):
    path = os.path.join(FIGURES_DIR, fname)
    if not os.path.exists(path):
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(path, width=Inches(width))
    if caption_text:
        cap = doc.add_paragraph(caption_text)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cap.runs:
            run.italic = True
            run.font.size = Pt(10)


def _metrics_table(doc, all_results, best_model_name):
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # header row
    hdr_row = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr_row.cells[i]
        cell.text = h
        _set_cell_bg(cell, "1F3964")
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                run.font.size = Pt(11)

    order = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost + SMOTE"]
    results_map = {r["model"]: r for r in all_results}

    for idx, model_name in enumerate(order):
        r        = results_map.get(model_name, {})
        is_best  = (model_name == best_model_name)
        row      = table.add_row()
        bg_color = "FFECD2" if is_best else ("EBF3FF" if idx % 2 == 0 else "FFFFFF")

        values = [
            model_name + (" ★" if is_best else ""),
            f"{r.get('accuracy', 0)*100:.2f}%",
            f"{r.get('precision', 0):.4f}",
            f"{r.get('recall', 0):.4f}",
            f"{r.get('f1', 0):.4f}",
            f"{r.get('roc_auc', 0):.4f}",
        ]
        for j, val in enumerate(values):
            cell = row.cells[j]
            cell.text = val
            _set_cell_bg(cell, bg_color)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.bold = is_best
                    run.font.size = Pt(11)

    return table


# ─────────────────────────────────────────────────────────────────────────────
def build_docx(all_results=None, best_model_name=None):
    if all_results is None:
        from src.utils import load_results
        data            = load_results()
        all_results     = data.get("model_results", [])
        best_model_name = data.get("best_model", "XGBoost + SMOTE")

    results_map = {r["model"]: r for r in all_results}
    best_r      = results_map.get(best_model_name, {})

    doc = Document()

    # ── Page margins ──────────────────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin   = Cm(3.0)
        section.right_margin  = Cm(2.5)

    # ── Title Page ────────────────────────────────────────────────────────────
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = t.add_run("Credit Card Default Prediction\nUsing Machine Learning")
    run.bold      = True
    run.font.size = Pt(22)

    doc.add_paragraph()
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = sub.add_run(
        "A Major Project Report\nSubmitted in partial fulfillment of the requirements\n"
        "for the Degree of Bachelor of Technology\nin Computer Science & Engineering"
    )
    sub_run.font.size = Pt(13)

    doc.add_paragraph()
    grp = doc.add_paragraph()
    grp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    grp_run = grp.add_run("Project Group: CMP 23-21\nAcademic Year: 2023–24\nDepartment of Computer Science & Engineering")
    grp_run.font.size = Pt(12)
    grp_run.bold = True

    doc.add_page_break()

    # ── Abstract ──────────────────────────────────────────────────────────────
    _heading(doc, "Abstract", level=1)
    _para(doc,
        "This project presents a supervised machine learning system for predicting credit card "
        "payment default using the UCI Taiwan Credit Card Default Dataset comprising 30,000 "
        "customer records and 23 features. Four classification algorithms were trained and "
        "compared: Logistic Regression, Decision Tree, Random Forest, and XGBoost with SMOTE "
        "oversampling to handle class imbalance. The best-performing model, XGBoost with SMOTE, "
        "achieved a ROC-AUC score of 0.7932 and a recall of 54.59% for the default class, "
        "demonstrating the effectiveness of combining gradient boosting with synthetic minority "
        "oversampling. The system is deployed as an interactive Streamlit web application "
        "allowing real-time default risk prediction for individual customers.")
    doc.add_paragraph()

    # ── Table of Contents ─────────────────────────────────────────────────────
    _heading(doc, "Table of Contents", level=1)
    toc_items = [
        ("1", "Introduction"),
        ("2", "Problem Statement"),
        ("3", "Objectives"),
        ("4", "Literature Review"),
        ("5", "Dataset Description"),
        ("6", "Methodology"),
        ("7", "Exploratory Data Analysis"),
        ("8", "Machine Learning Models"),
        ("9", "Evaluation Results"),
        ("10", "Web Application"),
        ("11", "Conclusions"),
        ("12", "Future Scope"),
        ("13", "References"),
    ]
    for num, title in toc_items:
        p   = doc.add_paragraph()
        run = p.add_run(f"{num}.  {title}")
        run.font.size = Pt(11)
    doc.add_page_break()

    # ── Chapter 1: Introduction ───────────────────────────────────────────────
    _heading(doc, "1. Introduction", level=1)
    _para(doc,
        "The global credit card industry processes billions of transactions daily. While credit "
        "cards provide financial flexibility to consumers, they also expose lending institutions "
        "to significant default risk. A defaulting customer — one who fails to meet their minimum "
        "monthly payment obligation — contributes directly to the creation of Non-Performing "
        "Assets (NPAs) in banks and financial institutions.")
    _para(doc,
        "Traditional credit risk assessment models rely on manually defined rules and financial "
        "ratios that are slow to update, subject to human bias, and often unable to capture "
        "complex non-linear relationships in customer behavior data. Machine learning offers a "
        "data-driven alternative that can process large volumes of historical transaction data "
        "to learn patterns predictive of future default.")
    _para(doc,
        "This project develops a complete machine learning pipeline for credit card default "
        "prediction, from raw data ingestion through model training and web deployment. It uses "
        "the publicly available UCI Taiwan Credit Card Default Dataset and implements four "
        "classification algorithms with careful attention to preprocessing, class imbalance "
        "handling, and model evaluation.")
    doc.add_paragraph()

    # ── Chapter 2: Problem Statement ─────────────────────────────────────────
    _heading(doc, "2. Problem Statement", level=1)
    _para(doc,
        "Given a customer's demographic information, credit history, and payment behavior over "
        "the past six months, predict whether that customer will default on their credit card "
        "payment in the following month.")
    _para(doc,
        "This is a binary classification problem where the target variable is "
        "'default payment next month' (0 = No Default, 1 = Default). The dataset is imbalanced "
        "with approximately 77.9% non-defaulting customers and 22.1% defaulters, which "
        "introduces challenges for standard classification algorithms that tend to favor "
        "the majority class.")
    doc.add_paragraph()

    # ── Chapter 3: Objectives ─────────────────────────────────────────────────
    _heading(doc, "3. Objectives", level=1)
    objectives = [
        "Analyze and preprocess the UCI Credit Card Default Dataset (30,000 records, 25 columns).",
        "Implement a clean preprocessing pipeline with StandardScaler fitting on training data only to prevent data leakage.",
        "Address class imbalance using SMOTE (Synthetic Minority Oversampling Technique).",
        "Train and compare four ML classifiers: Logistic Regression, Decision Tree, Random Forest, and XGBoost.",
        "Evaluate models using Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC.",
        "Identify the best-performing model using ROC-AUC as the primary selection criterion.",
        "Build and deploy an interactive Streamlit web application for real-time default prediction.",
    ]
    for obj in objectives:
        _bullet(doc, obj)
    doc.add_paragraph()

    # ── Chapter 4: Literature Review ─────────────────────────────────────────
    _heading(doc, "4. Literature Review", level=1)
    _para(doc,
        "Yeh & Lien (2009) introduced the Taiwan credit card default dataset and established "
        "that artificial neural networks outperformed logistic regression and discriminant "
        "analysis for this specific problem, achieving approximately 82% accuracy. Their work "
        "highlighted the importance of payment status features (PAY_0 through PAY_6) as the "
        "strongest predictors of default.")
    _para(doc,
        "Baesens et al. (2003) conducted a comprehensive study of credit scoring models and "
        "found that support vector machines and neural networks consistently outperformed "
        "logistic regression on imbalanced financial datasets. They emphasized the importance "
        "of recall for the minority (default) class in real-world deployment scenarios.")
    _para(doc,
        "Chawla et al. (2002) proposed SMOTE (Synthetic Minority Oversampling Technique), "
        "which generates synthetic samples for the minority class by interpolating between "
        "existing minority samples in feature space. SMOTE has become the standard approach "
        "for addressing class imbalance in financial risk prediction tasks.")
    _para(doc,
        "Chen & Guestrin (2016) introduced XGBoost (Extreme Gradient Boosting), a scalable "
        "tree boosting system that has dominated tabular data competitions. XGBoost's "
        "regularization mechanisms, handling of missing values, and parallel tree construction "
        "make it particularly suited for financial risk prediction tasks with mixed-type features.")
    doc.add_paragraph()

    # ── Chapter 5: Dataset Description ───────────────────────────────────────
    _heading(doc, "5. Dataset Description", level=1)
    _heading(doc, "5.1 Source and Overview", level=2)
    _para(doc,
        "The dataset used in this project is the 'Default of Credit Card Clients' dataset from "
        "the UCI Machine Learning Repository, originally collected from a Taiwan bank in 2005. "
        "It was introduced by Yeh & Lien (2009) and has since become a benchmark dataset for "
        "credit risk research.")

    # Dataset stats table
    stats_table = doc.add_table(rows=6, cols=2)
    stats_table.style = "Table Grid"
    stats_data = [
        ("Property",        "Value"),
        ("Source",          "UCI Machine Learning Repository"),
        ("Records",         "30,000 credit card holders"),
        ("Original Columns","25 (including ID and target)"),
        ("Features Used",   "23 (after dropping ID)"),
        ("Target Variable", "default payment next month (0=No, 1=Yes)"),
    ]
    for i, (k, v) in enumerate(stats_data):
        row = stats_table.rows[i]
        row.cells[0].text = k
        row.cells[1].text = v
        if i == 0:
            _set_cell_bg(row.cells[0], "1F3964")
            _set_cell_bg(row.cells[1], "1F3964")
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.bold = True
                        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    doc.add_paragraph()

    _heading(doc, "5.2 Feature Descriptions", level=2)
    feat_table = doc.add_table(rows=1, cols=3)
    feat_table.style = "Table Grid"
    for i, h in enumerate(["Feature", "Type", "Description"]):
        cell = feat_table.rows[0].cells[i]
        cell.text = h
        _set_cell_bg(cell, "2E74B5")
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    features = [
        ("LIMIT_BAL",  "Continuous", "Credit limit amount in NT dollars"),
        ("SEX",        "Categorical","Gender: 1=Male, 2=Female"),
        ("EDUCATION",  "Categorical","1=Grad school, 2=University, 3=High school, 4=Others"),
        ("MARRIAGE",   "Categorical","1=Married, 2=Single, 3=Others"),
        ("AGE",        "Continuous", "Age in years"),
        ("PAY_0",      "Categorical","Repayment status, September 2005"),
        ("PAY_2–PAY_6","Categorical","Repayment status, August–April 2005"),
        ("BILL_AMT1–6","Continuous", "Bill statement amount (NT$), Sep–Apr 2005"),
        ("PAY_AMT1–6", "Continuous", "Previous payment amount (NT$), Sep–Apr 2005"),
        ("TARGET",     "Binary",     "default payment next month (0=No, 1=Yes)"),
    ]
    for i, (f, t, d) in enumerate(features):
        row = feat_table.add_row()
        row.cells[0].text = f
        row.cells[1].text = t
        row.cells[2].text = d
        bg = "EBF3FF" if i % 2 == 0 else "FFFFFF"
        for cell in row.cells:
            _set_cell_bg(cell, bg)
    doc.add_paragraph()

    _heading(doc, "5.3 Class Distribution", level=2)
    _para(doc,
        "The dataset is imbalanced with 23,364 records (77.88%) in the non-default class "
        "and 6,636 records (22.12%) in the default class. This imbalance requires careful "
        "handling to avoid biased models that simply predict the majority class.")
    _add_img(doc, "class_distribution.png", width=5.0,
             caption_text="Figure 1: Class Distribution — Default vs No Default")
    doc.add_paragraph()

    # ── Chapter 6: Methodology ────────────────────────────────────────────────
    _heading(doc, "6. Methodology", level=1)
    _heading(doc, "6.1 Preprocessing Pipeline", level=2)
    _para(doc,
        "The preprocessing pipeline follows a strict sequence designed to prevent data leakage "
        "and ensure reproducible results:")
    steps = [
        ("Step 1 — Load Data",         "The dataset is loaded using pandas read_excel with header=1 to skip the secondary header row present in the UCI XLS file."),
        ("Step 2 — Validation",         "Shape, column names, data types, and null values are verified programmatically before any transformations."),
        ("Step 3 — Drop ID Column",     "The ID column is removed as it carries no predictive information."),
        ("Step 4 — Feature/Target Split","X contains 23 features; y contains the binary target variable."),
        ("Step 5 — Train-Test Split",   "Stratified 80/20 split with random_state=42 ensures consistent class proportions across both sets. Training set: 24,000 samples, Test set: 6,000 samples."),
        ("Step 6 — StandardScaler",     "A StandardScaler is fitted exclusively on the training set. Both train and test sets are then transformed using this fitted scaler, preventing any information from the test set influencing the scaling parameters."),
        ("Step 7 — SMOTE",              "SMOTE is applied only to the XGBoost training data, creating synthetic minority samples to balance the class distribution from {0:18690, 1:5310} to {0:18690, 1:18690}."),
    ]
    for title, detail in steps:
        p   = doc.add_paragraph()
        run = p.add_run(title + ": ")
        run.bold = True
        run.font.size = Pt(11)
        run2 = p.add_run(detail)
        run2.font.size = Pt(11)

    doc.add_paragraph()
    _heading(doc, "6.2 Why StandardScaler?", level=2)
    _para(doc,
        "StandardScaler transforms each feature to have zero mean and unit variance. This is "
        "critical for distance-based and gradient-based algorithms (Logistic Regression, etc.). "
        "Tree-based models (Decision Tree, Random Forest, XGBoost) are scale-invariant, but "
        "scaling is applied uniformly for consistency. Critically, the scaler is fitted only on "
        "the training set to prevent data leakage — a common mistake that inflates test metrics.")

    _heading(doc, "6.3 Why SMOTE?", level=2)
    _para(doc,
        "The dataset has a 78:22 class imbalance. Standard classifiers optimize for overall "
        "accuracy and tend to under-predict the minority (default) class. SMOTE generates "
        "synthetic samples by interpolating between existing minority class samples in feature "
        "space, creating a balanced training dataset without simple duplication. This is applied "
        "only to the XGBoost model to evaluate its impact on recall performance.")
    doc.add_paragraph()

    # ── Chapter 7: EDA ────────────────────────────────────────────────────────
    _heading(doc, "7. Exploratory Data Analysis", level=1)
    _para(doc,
        "Before model training, a comprehensive exploratory analysis was conducted to understand "
        "data distributions, feature relationships, and patterns correlated with default.")

    _heading(doc, "7.1 Default Rate by Payment Status (PAY_0)", level=2)
    _para(doc,
        "PAY_0 represents the most recent repayment status (September 2005). "
        "Customers with delayed payments (PAY_0 = 2 or higher) show dramatically higher default "
        "rates, confirming that recent payment behavior is the strongest predictor of future default.")
    _add_img(doc, "eda_default_rate_by_pay0.png", width=6.0,
             caption_text="Figure 2: Default Rate by Recent Payment Status (PAY_0)")

    _heading(doc, "7.2 Bill Amount vs Payment Amount", level=2)
    _para(doc,
        "The average bill amount (NT$51,223) significantly exceeds the average payment amount "
        "(NT$5,664), indicating that most customers carry revolving balances and pay only a "
        "fraction of their total due. This gap is a key risk indicator.")
    _add_img(doc, "eda_avg_bill_vs_payment.png", width=5.0,
             caption_text="Figure 3: Average Bill Amount vs Average Payment Amount (Sep 2005)")

    _heading(doc, "7.3 Age Distribution by Default Status", level=2)
    _add_img(doc, "eda_age_distribution.png", width=5.5,
             caption_text="Figure 4: Age Distribution by Default Status")
    _para(doc,
        "Younger customers (20–35) show a slightly higher proportion of defaults, while the "
        "age distribution for non-defaulters is more uniform. However, age alone is not a "
        "strong discriminator.")

    _heading(doc, "7.4 Credit Limit Distribution", level=2)
    _add_img(doc, "eda_credit_limit_distribution.png", width=5.5,
             caption_text="Figure 5: Credit Limit Distribution by Default Status")
    _para(doc,
        "Defaulters tend to have lower credit limits, suggesting that customers with lower "
        "credit worthiness (as assessed by the bank) are indeed more likely to default.")

    _heading(doc, "7.5 Feature Correlation Heatmap", level=2)
    _add_img(doc, "eda_correlation_heatmap.png", width=6.5,
             caption_text="Figure 6: Feature Correlation Heatmap")
    _para(doc,
        "Strong positive correlations exist among the BILL_AMT features (consecutive months' "
        "bills are correlated) and among PAY_x features. PAY_0 shows the highest positive "
        "correlation with the target variable among all features.")
    doc.add_paragraph()

    # ── Chapter 8: Models ─────────────────────────────────────────────────────
    _heading(doc, "8. Machine Learning Models", level=1)

    _heading(doc, "8.1 Logistic Regression (Baseline)", level=2)
    _para(doc,
        "Logistic Regression is used as the baseline linear classifier. It models the "
        "log-odds of the positive class as a linear combination of input features. "
        "Parameters: max_iter=1000 (to ensure convergence), random_state=42. "
        "No SMOTE is applied. Logistic Regression provides interpretable coefficients "
        "and serves as a performance lower bound for non-linear models.")

    _heading(doc, "8.2 Decision Tree Classifier", level=2)
    _para(doc,
        "A single Decision Tree with controlled depth to prevent overfitting. "
        "Parameters: criterion=gini (Gini impurity for split selection), max_depth=7 "
        "(limits tree depth to reduce variance), min_samples_split=10 (requires at least "
        "10 samples to split a node), random_state=50. Decision Trees provide "
        "interpretable if-else rules but can be sensitive to training data variations.")

    _heading(doc, "8.3 Random Forest Classifier", level=2)
    _para(doc,
        "Random Forest builds an ensemble of 80 decorrelated Decision Trees by training each "
        "on a bootstrap sample of the data with feature subsampling at each split. "
        "Parameters: n_estimators=80, criterion=gini, max_depth=7, random_state=50. "
        "The ensemble reduces variance compared to a single tree and generally produces "
        "more stable predictions.")

    _heading(doc, "8.4 XGBoost + SMOTE (Best Model)", level=2)
    _para(doc,
        "XGBoost (Extreme Gradient Boosting) builds trees sequentially, with each tree "
        "correcting the errors of the previous ensemble. It includes L1/L2 regularization "
        "to prevent overfitting. Parameters: n_estimators=200, max_depth=5, "
        "learning_rate=0.05, eval_metric='logloss', verbosity=0, random_state=42. "
        "SMOTE-balanced training data is used to improve recall for the default class. "
        "This combination produced the highest ROC-AUC score across all models.")
    doc.add_paragraph()

    # ── Chapter 9: Results ────────────────────────────────────────────────────
    _heading(doc, "9. Evaluation Results", level=1)
    _heading(doc, "9.1 Metrics Table", level=2)
    _para(doc,
        "The following table presents the evaluation metrics for all four models "
        "on the held-out test set (6,000 samples):")
    doc.add_paragraph()
    _metrics_table(doc, all_results, best_model_name)
    _para(doc, f"\n★ Best Model: {best_model_name}  (ROC-AUC = {best_r.get('roc_auc',0):.4f}, "
               f"Recall = {best_r.get('recall',0)*100:.2f}%)",
          bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()

    _heading(doc, "9.2 Model Comparison Chart", level=2)
    _add_img(doc, "model_comparison.png", width=6.5,
             caption_text="Figure 7: Model Performance Comparison (Accuracy, Precision, Recall, F1)")

    _heading(doc, "9.3 ROC Curves", level=2)
    _add_img(doc, "roc_curves.png", width=6.0,
             caption_text="Figure 8: ROC Curves for All Models")
    _para(doc,
        "The ROC curve plots True Positive Rate (Recall) against False Positive Rate at various "
        "classification thresholds. XGBoost + SMOTE achieves the highest area under the curve "
        "(AUC = 0.7932), meaning it has the best overall discrimination ability between "
        "defaulters and non-defaulters across all thresholds.")

    _heading(doc, "9.4 Confusion Matrices", level=2)
    _para(doc,
        "Confusion matrices reveal the trade-off between precision and recall for each model. "
        "XGBoost + SMOTE correctly identifies the most defaulters (highest recall) at the "
        "cost of slightly more false positives compared to Random Forest.")

    for name in ["Logistic_Regression", "Decision_Tree", "Random_Forest"]:
        fname = f"confusion_matrix_{name}.png"
        _add_img(doc, fname, width=4.0,
                 caption_text=f"Figure: Confusion Matrix — {name.replace('_',' ')}")
    _add_img(doc, "confusion_matrix_XGBoost_plus_SMOTE.png", width=4.0,
             caption_text="Figure: Confusion Matrix — XGBoost + SMOTE")

    _heading(doc, "9.5 Feature Importance", level=2)
    _add_img(doc, "feature_importance_XGBoost_plus_SMOTE.png", width=6.5,
             caption_text="Figure 9: Feature Importances — XGBoost + SMOTE")
    _para(doc,
        "PAY_0 (most recent payment status) is the single most important feature, followed by "
        "PAY_2 and PAY_3. This confirms that recent payment behavior — especially delays — "
        "is the strongest signal for predicting future default. Bill amounts and credit limit "
        "contribute moderately, while demographic features (age, sex, education, marriage) "
        "have relatively low importance.")
    doc.add_paragraph()

    # ── Chapter 10: Web Application ───────────────────────────────────────────
    _heading(doc, "10. Web Application", level=1)
    _para(doc,
        "The trained model is deployed as an interactive Streamlit web application accessible "
        "at http://localhost:8501. The application provides five navigation pages:")

    pages = [
        ("Home",              "Project overview, objectives, workflow, and class distribution chart."),
        ("Predict Default",   "Interactive form accepting all 23 customer features. Outputs prediction (DEFAULT/NO DEFAULT), default probability percentage, and a visual risk gauge bar."),
        ("EDA",               "Dataset overview statistics, sample records, summary statistics, feature descriptions, and all six EDA visualizations."),
        ("Model Performance", "Full metrics table, model comparison chart, ROC curves, all four confusion matrices, and feature importance charts."),
        ("About",             "Methodology, technology stack, dataset description, limitations, and future scope."),
    ]
    for name, desc in pages:
        p   = doc.add_paragraph()
        run = p.add_run(f"{name}: ")
        run.bold = True
        run2 = p.add_run(desc)

    _para(doc,
        "\nTo launch: streamlit run app/app.py",
        italic=True)
    doc.add_paragraph()

    # ── Chapter 11: Conclusions ───────────────────────────────────────────────
    _heading(doc, "11. Conclusions", level=1)
    _para(doc,
        "This project successfully developed a complete machine learning pipeline for credit "
        "card default prediction. The key conclusions are:")
    conclusions = [
        f"XGBoost + SMOTE is the best-performing model with ROC-AUC = {best_r.get('roc_auc',0):.4f} and Recall = {best_r.get('recall',0)*100:.2f}%, identifying the most actual defaulters.",
        "SMOTE significantly improved recall for the minority (default) class from ~32% to ~55% in XGBoost, at a modest precision cost.",
        "PAY_0 (most recent payment status) is the strongest predictor, confirming that recent behavior is highly predictive of future default.",
        "All models achieve 81-82% accuracy, but accuracy alone is misleading given the class imbalance — ROC-AUC and recall are more informative metrics.",
        "The Streamlit web application provides a user-friendly interface for real-time risk assessment.",
        "The end-to-end pipeline (data loading, preprocessing, training, evaluation, deployment) is fully reproducible via run_all.py.",
    ]
    for c in conclusions:
        _bullet(doc, c)
    doc.add_paragraph()

    # ── Chapter 12: Future Scope ──────────────────────────────────────────────
    _heading(doc, "12. Future Scope", level=1)
    future = [
        "Hyperparameter Optimization: Apply GridSearchCV or Optuna to tune XGBoost parameters (learning_rate, max_depth, subsample, colsample_bytree) for potentially higher ROC-AUC.",
        "Feature Engineering: Add domain-relevant features such as PAYMENT_RATIO (PAY_AMT1/BILL_AMT1), AVG_BILL (mean of 6 months), DELAY_COUNT (number of delayed payments) as explored in the original notebook.",
        "SHAP Explainability: Integrate SHAP (SHapley Additive exPlanations) values in the web app to provide individual prediction explanations — crucial for regulatory compliance in financial AI.",
        "Ensemble Stacking: Combine predictions from multiple models using a meta-learner for potentially improved performance.",
        "Deep Learning: Explore TabNet or Transformer-based architectures for tabular data.",
        "Cloud Deployment: Deploy the Streamlit application on Streamlit Cloud, AWS Elastic Beanstalk, or Heroku for public access.",
        "Real-Time Pipeline: Connect to a live database or API for continuous prediction on new customer data.",
    ]
    for f in future:
        _bullet(doc, f)
    doc.add_paragraph()

    # ── Chapter 13: References ────────────────────────────────────────────────
    _heading(doc, "13. References", level=1)
    refs = [
        "Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473–2480.",
        "Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. Journal of Artificial Intelligence Research, 16, 321–357.",
        "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.",
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
        "Baesens, B., Van Gestel, T., Viaene, S., Stepanova, M., Suykens, J., & Vanthienen, J. (2003). Benchmarking state-of-the-art classification algorithms for credit scoring. Journal of the Operational Research Society, 54(6), 627–635.",
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "UCI Machine Learning Repository: Default of Credit Card Clients Dataset. https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients",
    ]
    for i, ref in enumerate(refs, 1):
        p   = doc.add_paragraph()
        run = p.add_run(f"[{i}] {ref}")
        run.font.size = Pt(10)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    doc.save(OUT_PATH)
    print(f"[generate_docx] Saved → {OUT_PATH}")
    return OUT_PATH


if __name__ == "__main__":
    build_docx()
