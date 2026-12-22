# Credit Card Default Prediction

Machine-learning project for predicting whether a credit card customer will default in the next month.

## Main project

The application, source code, data, models, and generated outputs are under [CreditCardDefault/MAJOR_PROJECT/](/C:/Users/ayush/sans%20project/CreditCardDefault/CreditCardDefault/MAJOR_PROJECT).

```bash
cd CreditCardDefault/MAJOR_PROJECT
python build.py
streamlit run app/app.py
```

See [the project README](</C:/Users/ayush/sans project/CreditCardDefault/CreditCardDefault/MAJOR_PROJECT/README.md>) for setup and results.

## link :
https://sarmistha11-nayak-c-creditcarddefaultmajor-projectappapp-4or5pr.streamlit.app/

---

### Abstract

Supervised ML system to predict whether a credit card holder will default on their next monthly
payment. Uses the UCI Taiwan Credit Card Default Dataset (30,000 records, 23 features) and
trains/compares four classifiers. **Best model: XGBoost + SMOTE (ROC-AUC = 0.7932)**. Deployed
as a Streamlit web application.

---

### Quick Start

```bash
# From the project root — installs deps, trains models, generates all outputs
python run_all.py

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
├── run_all.py              ← One-shot: install + train + generate docs
├── generate_pptx.py        ← PowerPoint generator
├── generate_docx.py        ← DOCX report generator
├── requirements.txt
├── README.md
├── PRELIMINARY_GUIDE.md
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
└── outputs/
    ├── figures/            ← All charts (PNG)
    ├── results/
    │   └── model_results.json
    ├── CMP_23_21_Presentation.pptx
    └── CMP_23_21_Report.docx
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
