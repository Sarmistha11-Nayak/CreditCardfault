# Credit Card Default Prediction
## CMP 23-21 — Major Project

---

### Abstract

Supervised ML system to predict whether a credit card holder will default on their next monthly
payment. Uses the UCI Taiwan Credit Card Default Dataset (30,000 records, 23 features) and
trains/compares four classifiers. **Best model: XGBoost + SMOTE (ROC-AUC = 0.7932)**. Deployed
as a Streamlit web application.

---

### Quick Start

```bash
# From the project root — checks dependencies, trains models, and generates outputs
python build.py

# Then launch the app
streamlit run app/app.py
# → http://localhost:8501
```

---

### Actual Results

| Model               | Accuracy | Precision | Recall | F1     | ROC-AUC |
|--------------------|----------|-----------|--------|--------|---------|
| Logistic Regression | 81.95%   | 0.6561    | 0.3376 | 0.4470 | 0.7694  |
| Decision Tree       | 81.68%   | 0.6271    | 0.3809 | 0.4739 | 0.7358  |
| Random Forest       | 81.92%   | 0.6695    | 0.3241 | 0.4370 | 0.7720  |
| **XGBoost + SMOTE** | **81.03%**|**0.5789**|**0.5459**|**0.5619**|**0.7932**|

---

### Structure

```
MAJOR_PROJECT/
├── build.py                ← Main build and verification entry point
├── generate_pptx.py        ← PowerPoint generator
├── generate_docx.py        ← DOCX report generator
├── requirements.txt
├── README.md
├── data/
│   └── default_credit_card.xls
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   ├── evaluation.py
│   └── utils.py
├── app/
│   └── app.py              ← Streamlit app (5 pages)
├── models/                 ← Created after training
│   ├── best_model.pkl
│   ├── all_models.pkl
│   └── scaler.pkl
├── notebooks/
│   └── CMP_23_21_clean.ipynb
├── docs/
│   ├── PRELIMINARY_GUIDE.md
│   ├── reports/
│   └── references/
├── archive/
│   └── Older app, script, log, and source variants
└── outputs/
    ├── figures/            ← All charts (PNG)
    ├── results/
    │   └── model_results.json
    ├── CMP_23_21_Final_Presentation.pptx
    └── CMP_23_21_Final_Report.docx
```

---

### Dataset

- **Source:** UCI ML Repository — Default of Credit Card Clients (Taiwan, 2005)
- **Records:** 30,000 | **Features:** 23 | **Missing values:** None
- **Target:** `default payment next month` (0=No, 1=Yes)
- **Class balance:** 77.9% No Default / 22.1% Default

---

### Tech Stack

Python · pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn · matplotlib · seaborn ·
Streamlit · joblib · python-pptx · python-docx
