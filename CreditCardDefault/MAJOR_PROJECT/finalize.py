"""
finalize.py  —  Re-generate PPT, DOCX, and verify all files.
Models are already trained. This skips training and just regenerates docs + checks.
"""
import os, sys, shutil, traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "finalize.log")
sys.path.insert(0, BASE_DIR)

lines = []
def log(msg=""):
    lines.append(str(msg)); print(msg, flush=True)
    with open(LOG_PATH, "w") as f: f.write("\n".join(lines))

log("=" * 60)
log("CMP 23-21  —  FINALIZE: Re-generate docs + verify")
log("=" * 60)

# Load saved results
from src.utils import load_results
data = load_results()
all_results     = data.get("model_results", [])
best_model_name = data.get("best_model", "Random Forest")
log(f"\nLoaded results. Best model: {best_model_name}")
log(f"Models in results: {[r['model'] for r in all_results]}")

# Generate PowerPoint
log("\n[STEP 1] Generating PowerPoint...")
try:
    from generate_pptx import build_pptx
    pptx_path  = build_pptx(all_results, best_model_name)
    final_pptx = os.path.join(BASE_DIR, "outputs", "CMP_23_21_Final_Presentation.pptx")
    shutil.copy(pptx_path, final_pptx)
    sz = os.path.getsize(final_pptx)
    log(f"  PPT saved: {final_pptx}  ({sz:,} bytes)")
except Exception as e:
    log(f"  PPTX FAILED: {e}")
    log(traceback.format_exc())

# Generate DOCX
log("\n[STEP 2] Generating DOCX...")
try:
    from generate_docx import build_docx
    docx_path  = build_docx(all_results, best_model_name)
    final_docx = os.path.join(BASE_DIR, "outputs", "CMP_23_21_Final_Report.docx")
    shutil.copy(docx_path, final_docx)
    sz = os.path.getsize(final_docx)
    log(f"  DOCX saved: {final_docx}  ({sz:,} bytes)")
except Exception as e:
    log(f"  DOCX FAILED: {e}")
    log(traceback.format_exc())

# Verify all files
log("\n[STEP 3] File verification...")

required = {
    "Dataset":                   "data/default_credit_card.xls",
    "Trained model (best)":      "models/best_model.pkl",
    "All models":                "models/all_models.pkl",
    "Scaler":                    "models/scaler.pkl",
    "Results JSON":              "outputs/results/model_results.json",
    "Streamlit app":             "app/app.py",
    "requirements.txt":          "requirements.txt",
    "README.md":                 "README.md",
    "PRELIMINARY_GUIDE.md":      "PRELIMINARY_GUIDE.md",
    "Clean notebook":            "notebooks/CMP_23_21_clean.ipynb",
    "FINAL PPT":                 "outputs/CMP_23_21_Final_Presentation.pptx",
    "FINAL DOCX":                "outputs/CMP_23_21_Final_Report.docx",
    "Figure: class_distribution":            "outputs/figures/class_distribution.png",
    "Figure: eda_pay0":                      "outputs/figures/eda_default_rate_by_pay0.png",
    "Figure: eda_bill_vs_payment":           "outputs/figures/eda_avg_bill_vs_payment.png",
    "Figure: eda_age":                       "outputs/figures/eda_age_distribution.png",
    "Figure: eda_credit_limit":              "outputs/figures/eda_credit_limit_distribution.png",
    "Figure: eda_heatmap":                   "outputs/figures/eda_correlation_heatmap.png",
    "Figure: cm_logistic":                   "outputs/figures/confusion_matrix_Logistic_Regression.png",
    "Figure: cm_dt":                         "outputs/figures/confusion_matrix_Decision_Tree.png",
    "Figure: cm_rf":                         "outputs/figures/confusion_matrix_Random_Forest.png",
    "Figure: cm_xgb":                        "outputs/figures/confusion_matrix_XGBoost_plus_SMOTE.png",
    "Figure: roc_curves":                    "outputs/figures/roc_curves.png",
    "Figure: model_comparison":              "outputs/figures/model_comparison.png",
    "Figure: feat_importance_rf":            "outputs/figures/feature_importance_Random_Forest.png",
    "Figure: feat_importance_dt":            "outputs/figures/feature_importance_Decision_Tree.png",
    "Figure: feat_importance_xgb":           "outputs/figures/feature_importance_XGBoost_plus_SMOTE.png",
}

all_ok = True
for name, rel in required.items():
    path   = os.path.join(BASE_DIR, rel)
    exists = os.path.exists(path)
    sz     = os.path.getsize(path) if exists else 0
    tag    = "[OK]" if exists else "[!!]"
    log(f"  {tag}  {name}: {'OK  (' + str(sz) + ' bytes)' if exists else 'MISSING'}")
    if not exists:
        all_ok = False

# Test prediction
log("\n[STEP 4] Prediction test...")
try:
    from src.predict import predict
    from src.data_preprocessing import load_data
    df     = load_data()
    df     = df.drop(columns=["ID", "default payment next month"], errors="ignore")
    sample = {k: int(v) for k, v in df.median().to_dict().items()}
    res    = predict(sample)
    log(f"  Prediction:  {res['label']}")
    if res['probability'] is not None:
        log(f"  Probability: {res['probability']:.4f}  ({res['probability']*100:.2f}% default risk)")
    log("  PASSED")
except Exception as e:
    log(f"  FAILED: {e}")
    log(traceback.format_exc())

log("\n" + "=" * 60)
log("FINAL SUMMARY")
log("=" * 60)
log(f"\nAll files present: {all_ok}")
log(f"\n{'ACTUAL TRAINED RESULTS':}")
for r in all_results:
    log(f"  {r['model']:25s}  acc={r['accuracy']:.4f}  auc={r.get('roc_auc',0):.4f}")
log(f"\nBest model: {best_model_name}")

log(f"""
FINAL DELIVERABLE LOCATIONS:
  PPT:       outputs/CMP_23_21_Final_Presentation.pptx
  DOCX:      outputs/CMP_23_21_Final_Report.docx
  Model:     models/best_model.pkl
  Scaler:    models/scaler.pkl
  App:       app/app.py
  Notebook:  notebooks/CMP_23_21_clean.ipynb
  Figures:   outputs/figures/  (15 PNGs)
  Results:   outputs/results/model_results.json

LAUNCH APP:
  streamlit run app/app.py
  Then open: http://localhost:8501
""")
log(f"Log: {LOG_PATH}")
