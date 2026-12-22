# Preliminary Evaluation Guide
## Credit Card Default Prediction — CMP 23-21

---

## 1. Project Introduction

**Title:** Credit Card Default Prediction Using Machine Learning

This project builds an automated system that predicts whether a credit card customer will
default on their payment next month. It uses a real dataset of 30,000 customers from a Taiwan
bank (2005) and trains four machine learning models, ultimately deploying the best model in a
web application that any user can interact with in real time.

---

## 2. Problem Statement

Banks face heavy losses when customers default on credit card payments without warning.
Traditional methods of risk assessment are slow, manual, and inconsistent. An ML-based
prediction system can:

- Process thousands of records instantly
- Identify high-risk customers proactively before default occurs
- Enable targeted early intervention (credit limit adjustment, payment plans)
- Reduce financial losses for lending institutions
- Remove human bias from the risk classification process

---

## 3. Motivation

- Credit card defaults are a major cause of Non-Performing Assets (NPAs) in banks.
- Taiwan's credit card market saw widespread defaults in 2006 — this dataset captures the pre-crisis period (2005).
- Machine learning offers objective, data-driven risk classification at scale.
- The project demonstrates how AI can be applied to a real-world, high-stakes financial problem.

---

## 4. Objectives

1. Analyze and preprocess the 30,000-customer credit card dataset.
2. Train and compare four ML classifiers using a rigorous pipeline.
3. Handle class imbalance using SMOTE oversampling.
4. Select the best model using ROC-AUC as the primary evaluation metric.
5. Deploy the model as an interactive web application for real-time prediction.

---

## 5. Dataset Explanation

| Property        | Value                                                         |
|----------------|---------------------------------------------------------------|
| Source          | UCI Machine Learning Repository                               |
| Country/Year    | Taiwan, 2005                                                  |
| Records         | 30,000 credit card holders                                    |
| Original Columns| 25 (ID + 23 features + target)                               |
| Features Used   | 23 (ID dropped, target separate)                              |
| Target          | `default payment next month` — binary (0=No, 1=Yes)          |
| Class Balance   | 77.9% No Default (23,364) / 22.1% Default (6,636)            |
| Missing Values  | **None** — clean dataset, no imputation required              |

### Feature Groups

| Group             | Features                                                         |
|------------------|------------------------------------------------------------------|
| Demographics      | LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE                        |
| Repayment Status  | PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6 (Sep–Apr 2005)        |
| Bill Amounts      | BILL_AMT1–6 — monthly statement amounts (NT$)                   |
| Payment Amounts   | PAY_AMT1–6 — monthly actual payments (NT$)                      |

### PAY_x Encoding

| Value | Meaning                          |
|-------|----------------------------------|
| -2    | No consumption                   |
| -1    | Paid duly (on time)              |
| 0     | Use of revolving credit          |
| 1–9   | Payment delay of 1–9+ months     |

---

## 6. Methodology Summary

```
Dataset (30,000 records, 25 columns)
           ↓
Load with pandas (header=1 to skip secondary header row)
           ↓
Validate (shape, nulls, dtypes, column names)
           ↓
Drop ID column → 23 features remain
           ↓
Feature/Target split  (X: 23 features, y: target)
           ↓
Stratified 80/20 Train-Test Split (random_state=42)
  → Train: 24,000 samples  |  Test: 6,000 samples
           ↓
StandardScaler.fit_transform(X_train)  ←── fit on TRAIN only
StandardScaler.transform(X_test)       ←── no data leakage
           ↓
SMOTE on X_train for XGBoost only
  → Before: {0:18690, 1:5310}
  → After:  {0:18690, 1:18690}  (balanced)
           ↓
Train 4 models:
  1. Logistic Regression   (max_iter=1000)
  2. Decision Tree         (gini, depth=7, min_split=10)
  3. Random Forest         (80 trees, gini, depth=7)
  4. XGBoost + SMOTE       (200 trees, depth=5, lr=0.05)
           ↓
Evaluate on Test Set (6,000 samples)
  Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
           ↓
Select best model by ROC-AUC → XGBoost + SMOTE (0.7932)
           ↓
Save: models/best_model.pkl + models/scaler.pkl
           ↓
Streamlit Web Application
```

---

## 7. Actual Evaluation Results

| Model               | Accuracy | Precision | Recall | F1     | ROC-AUC |
|--------------------|----------|-----------|--------|--------|---------|
| Logistic Regression | 81.95%   | 0.6561    | 0.3376 | 0.4470 | 0.7694  |
| Decision Tree       | 81.68%   | 0.6271    | 0.3809 | 0.4739 | 0.7358  |
| Random Forest       | 81.92%   | 0.6695    | 0.3241 | 0.4370 | 0.7720  |
| **XGBoost + SMOTE** | **81.03%**| **0.5789**| **0.5459**| **0.5619**| **0.7932** |

**Best Model: XGBoost + SMOTE**

### Why XGBoost + SMOTE wins:
- **Highest ROC-AUC (0.7932)** — best overall discrimination between defaulters and non-defaulters
- **Highest Recall (54.59%)** — correctly identifies the most actual defaulters, which is what matters most in a credit risk scenario
- **Highest F1-Score (0.5619)** — best balance between precision and recall
- SMOTE dramatically improved recall from ~32% (without SMOTE) to ~55% for the default class

---

## 8. Key Insights from EDA

1. **PAY_0 is the strongest predictor** — Customers with delayed payments (PAY_0 ≥ 2) have 50–70%+ default rates vs <10% for on-time payers.
2. **Average bill (NT$51,223) >> Average payment (NT$5,664)** — Most customers carry revolving balances, paying only ~11% of their bill. This gap is a key risk signal.
3. **Lower credit limits correlate with default** — Defaulters tend to have lower LIMIT_BAL, suggesting the bank's original credit assessment is informative.
4. **Age distribution** — Younger customers (20–35) show slightly higher default proportions.
5. **Strong bill-to-bill correlation** — BILL_AMT1–6 are highly correlated (consecutive months), which is expected but means they carry partially redundant information.

---

## 9. How to Run the Project

### Prerequisites
```
Python 3.8+
```

### Option A: One-shot setup (recommended)
```bash
cd C:\Users\sabya\OneDrive\Desktop\MAJOR_PROJECT
python run_all.py
```
This installs dependencies, trains all models, generates all figures, creates the PowerPoint and DOCX report, and prints the launch command.

### Option B: Manual step-by-step
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models + generate all figures
python -m src.train_model

# 3. Generate PowerPoint
python generate_pptx.py

# 4. Generate DOCX Report
python generate_docx.py

# 5. Launch web app
streamlit run app/app.py
```

### Web App
After running, open: **http://localhost:8501**

---

## 10. Project File Structure

```
MAJOR_PROJECT/
├── run_all.py                      ← One-shot setup: install + train + generate docs
├── generate_pptx.py                ← Generates PowerPoint presentation
├── generate_docx.py                ← Generates project report (DOCX)
├── requirements.txt
├── README.md
├── PRELIMINARY_GUIDE.md            ← This file
│
├── data/
│   └── default_credit_card.xls     ← Dataset (30,000 records)
│
├── src/
│   ├── data_preprocessing.py       ← Load, validate, scale, split
│   ├── train_model.py              ← Train all 4 models, save best
│   ├── predict.py                  ← Single-customer prediction
│   ├── evaluation.py               ← Metrics + all visualization functions
│   └── utils.py                    ← Shared paths, helpers
│
├── app/
│   └── app.py                      ← Streamlit web application (5 pages)
│
├── models/                         ← Created after training
│   ├── best_model.pkl              ← XGBoost + SMOTE (best)
│   ├── all_models.pkl              ← All 4 trained models
│   └── scaler.pkl                  ← Fitted StandardScaler
│
├── notebooks/
│   └── CMP_23_21_clean.ipynb       ← Clean notebook (no Colab dependencies)
│
└── outputs/
    ├── figures/                    ← All generated charts (PNG)
    ├── results/
    │   └── model_results.json      ← Metrics for all models
    ├── CMP_23_21_Presentation.pptx ← Generated PowerPoint
    └── CMP_23_21_Report.docx       ← Generated project report
```

---

## 11. Technologies Used

| Component         | Technology                |
|------------------|--------------------------|
| Language          | Python 3.x               |
| Data Processing   | pandas, NumPy            |
| Machine Learning  | scikit-learn, XGBoost    |
| Class Imbalance   | imbalanced-learn (SMOTE) |
| Visualization     | matplotlib, seaborn      |
| Web Application   | Streamlit                |
| Model Persistence | joblib                   |
| Data Format       | Excel (.xls) via xlrd    |
| Report Generation | python-pptx, python-docx |

---

## 12. Common Questions for Evaluation

**Q: Why was ROC-AUC chosen as the primary metric instead of Accuracy?**
A: The dataset is class-imbalanced (78:22). A model that always predicts "No Default" would achieve 77.9% accuracy without learning anything useful. ROC-AUC measures discrimination ability across all thresholds and is robust to class imbalance.

**Q: Why is SMOTE only applied to the XGBoost model?**
A: To isolate and demonstrate SMOTE's effect. Applying SMOTE to all models would make it harder to compare the base algorithms fairly. XGBoost was selected for SMOTE because gradient boosting is known to benefit most from balanced training data.

**Q: Why is the scaler fitted only on training data?**
A: To prevent data leakage. If the scaler were fitted on the full dataset (including test data), the test set statistics would influence the scaling parameters, giving an optimistic but unrealistic evaluation of model performance.

**Q: What does PAY_0 mean and why is it important?**
A: PAY_0 is the most recent repayment status (September 2005). A value of -1 means the customer paid on time; values of 1–9 indicate payment delays of 1–9+ months. It is the single strongest predictor because recent payment behavior is highly indicative of future default.

**Q: Why does XGBoost have lower accuracy than other models but higher ROC-AUC?**
A: XGBoost + SMOTE trades some accuracy for significantly better recall (54.59% vs 32–38% for other models). It catches more actual defaulters but also has more false alarms. In credit risk, missing a defaulter (false negative) is typically more costly than a false alarm (false positive), making recall and ROC-AUC more relevant than raw accuracy.

**Q: How does the web application work end-to-end?**
A: The app loads the pre-trained model and scaler from disk using joblib. User inputs are collected via Streamlit form widgets, assembled into a DataFrame, scaled using the loaded scaler, and passed to model.predict() and model.predict_proba(). The result is displayed with a probability gauge.

---

## 13. Limitations

- The dataset is from 2005 Taiwan — spending behavior, interest rates, and credit norms differ across regions and time periods.
- The model is trained on historical data and may not capture evolving economic conditions (e.g., inflation spikes, recessions).
- SMOTE generates synthetic samples by interpolation — these are not real customer records and may introduce noise.
- No hyperparameter tuning was performed; the parameters were selected based on the original notebook's experiments.
- Feature engineering (PAYMENT_RATIO, DELAY_COUNT) was explored in the original notebook but not included in the final model for reproducibility.

---

*CMP 23-21 | Department of Computer Science & Engineering | Academic Year 2023–24*
