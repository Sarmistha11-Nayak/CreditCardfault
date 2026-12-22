# -*- coding: utf-8 -*-
"""
build.py  -  Complete build for SABYASACHI-062-PAPER implementation
Run once:  python build.py
"""
import os, sys, shutil, traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "build.log")
sys.path.insert(0, BASE_DIR)

lines = []
def log(msg=""):
    lines.append(str(msg)); print(msg, flush=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f: f.write("\n".join(lines))

log("=" * 65)
log("CMP 23-21  -  BUILD: SABYASACHI-062-PAPER implementation")
log("=" * 65)

# ── Import check ──────────────────────────────────────────────────────────────
log("\n[STEP 1] Checking imports...")
failed = []
checks = {
    "pandas":      "import pandas as pd; print(pd.__version__)",
    "numpy":       "import numpy as np; print(np.__version__)",
    "sklearn":     "import sklearn; print(sklearn.__version__)",
    "xgboost":     "import xgboost; print(xgboost.__version__)",
    "catboost":    "import catboost; print(catboost.__version__)",
    "lightgbm":    "import lightgbm; print(lightgbm.__version__)",
    "imblearn":    "import imblearn; print(imblearn.__version__)",
    "matplotlib":  "import matplotlib; print(matplotlib.__version__)",
    "seaborn":     "import seaborn; print(seaborn.__version__)",
    "joblib":      "import joblib; print(joblib.__version__)",
    "xlrd":        "import xlrd; print(xlrd.__version__)",
    "pptx":        "import pptx; print(pptx.__version__)",
    "docx":        "import docx; print('ok')",
    "shap":        "import shap; print(shap.__version__)",
    "tabnet":      "from pytorch_tabnet.tab_model import TabNetClassifier; print('ok')",
}
for name, code in checks.items():
    import subprocess
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode == 0:
        log(f"  {name:12s}: {r.stdout.strip()}")
    else:
        log(f"  {name:12s}: MISSING")
        if name not in ["shap", "tabnet"]:
            failed.append(name)
        else:
            log(f"             (optional - will skip {name} features if absent)")

if failed:
    log(f"\nMISSING REQUIRED packages: {failed}")
    log("Run:  pip install " + " ".join(failed))
    sys.exit(1)
log("  Core imports OK.")

# ── Train models ──────────────────────────────────────────────────────────────
log("\n[STEP 2] Training all models...")
try:
    from src.train_model import train_all
    adv_models, adv_results, base_results, best_model_name, feature_names = train_all()
    log(f"\nTraining complete. Best model: {best_model_name}")
except Exception as e:
    log(f"TRAINING FAILED: {e}")
    log(traceback.format_exc())
    sys.exit(1)

# ── Generate PPT ──────────────────────────────────────────────────────────────
log("\n[STEP 3] Generating PowerPoint...")
try:
    from generate_pptx import build_pptx
    all_res = base_results + adv_results
    pptx_path  = build_pptx(all_res, best_model_name)
    final_pptx = os.path.join(BASE_DIR, "outputs", "CMP_23_21_Final_Presentation.pptx")
    shutil.copy(pptx_path, final_pptx)
    log(f"  PPT: {final_pptx}  ({os.path.getsize(final_pptx):,} bytes)")
except Exception as e:
    log(f"  PPT FAILED: {e}"); log(traceback.format_exc())

# ── Generate DOCX ─────────────────────────────────────────────────────────────
log("\n[STEP 4] Generating DOCX report...")
try:
    from generate_docx import build_docx
    docx_path  = build_docx(all_res, best_model_name)
    final_docx = os.path.join(BASE_DIR, "outputs", "CMP_23_21_Final_Report.docx")
    shutil.copy(docx_path, final_docx)
    log(f"  DOCX: {final_docx}  ({os.path.getsize(final_docx):,} bytes)")
except Exception as e:
    log(f"  DOCX FAILED: {e}"); log(traceback.format_exc())

# ── Verify all files ──────────────────────────────────────────────────────────
log("\n[STEP 5] Verifying files...")
required = {
    "Dataset":         "data/default_credit_card.xls",
    "Best model":      "models/best_model.pkl",
    "Scaler":          "models/scaler.pkl",
    "Results JSON":    "outputs/results/model_results.json",
    "Streamlit app":   "app/app.py",
    "requirements":    "requirements.txt",
    "README":          "README.md",
    "GUIDE":           "PRELIMINARY_GUIDE.md",
    "Notebook":        "notebooks/CMP_23_21_clean.ipynb",
    "Final PPT":       "outputs/CMP_23_21_Final_Presentation.pptx",
    "Final DOCX":      "outputs/CMP_23_21_Final_Report.docx",
}
figs = [
    "class_distribution.png", "eda_smote_effect.png",
    "eda_default_rate_by_pay0.png", "eda_correlation_heatmap.png",
    "confusion_matrix_XGBoost.png", "confusion_matrix_CatBoost.png",
    "confusion_matrix_LightGBM.png", "confusion_matrix_Balanced_RF.png",
    "roc_curves.png", "pr_curves.png",
    "model_comparison.png", "baseline_vs_advanced.png",
    "feature_importance_XGBoost.png", "feature_importance_Balanced_RF.png",
]
for fig in figs:
    required[f"fig:{fig}"] = f"outputs/figures/{fig}"

all_ok = True
for name, rel in required.items():
    path = os.path.join(BASE_DIR, rel)
    ok   = os.path.exists(path)
    sz   = os.path.getsize(path) if ok else 0
    log(f"  {'[OK]' if ok else '[!!]'}  {name}: {'OK ('+str(sz)+' bytes)' if ok else 'MISSING'}")
    if not ok: all_ok = False

# ── Prediction test ───────────────────────────────────────────────────────────
log("\n[STEP 6] Prediction test...")
try:
    import joblib, pandas as pd
    from src.data_preprocessing import load_data, recode_categories, engineer_features, TARGET_COL
    from src.utils import load_results

    res   = load_results()
    feats = res.get("feature_names", feature_names)
    model = joblib.load(os.path.join(BASE_DIR, "models", "best_model.pkl"))
    sc    = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))

    df_raw = load_data()
    df_raw = recode_categories(df_raw)
    df_raw = engineer_features(df_raw)
    df_raw = df_raw.drop(columns=["ID"], errors="ignore")
    sample = df_raw.drop(columns=[TARGET_COL]).median().to_dict()
    row    = pd.DataFrame([sample])[feats]
    scaled = sc.transform(row)
    scaled_df = pd.DataFrame(scaled, columns=feats)
    pred   = int(model.predict(scaled_df)[0])
    prob   = float(model.predict_proba(scaled_df)[0][1])
    log(f"  Prediction: {'DEFAULT' if pred==1 else 'NO DEFAULT'}  "
        f"Probability: {prob:.4f}  PASSED")
except Exception as e:
    log(f"  Prediction test FAILED: {e}"); log(traceback.format_exc())

# ── Summary ───────────────────────────────────────────────────────────────────
log("\n" + "=" * 65)
log("BUILD COMPLETE" if all_ok else "BUILD COMPLETE WITH WARNINGS")
log("=" * 65)
log(f"\nAll files present: {all_ok}")
log(f"\nFinal deliverables:")
log(f"  PPT:   outputs/CMP_23_21_Final_Presentation.pptx")
log(f"  DOCX:  outputs/CMP_23_21_Final_Report.docx")
log(f"  Model: models/best_model.pkl")
log(f"  App:   app/app.py")
log(f"\nLaunch app:")
log(f"  streamlit run app/app.py")
log(f"\nBuild log: {LOG_PATH}")
