# -*- coding: utf-8 -*-
"""Quick import check — writes result to check_imports.log"""
import sys, os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE_DIR, "check_imports.log")

results = []
packages = {
    "pandas":    "import pandas as pd; print(pd.__version__)",
    "numpy":     "import numpy as np; print(np.__version__)",
    "sklearn":   "import sklearn; print(sklearn.__version__)",
    "xgboost":   "import xgboost; print(xgboost.__version__)",
    "catboost":  "import catboost; print(catboost.__version__)",
    "lightgbm":  "import lightgbm; print(lightgbm.__version__)",
    "imblearn":  "import imblearn; print(imblearn.__version__)",
    "shap":      "import shap; print(shap.__version__)",
    "tabnet":    "from pytorch_tabnet.tab_model import TabNetClassifier; print('ok')",
    "matplotlib":"import matplotlib; print(matplotlib.__version__)",
    "streamlit": "import streamlit; print(streamlit.__version__)",
    "joblib":    "import joblib; print(joblib.__version__)",
    "xlrd":      "import xlrd; print(xlrd.__version__)",
    "pptx":      "import pptx; print(pptx.__version__)",
    "docx":      "import docx; print('ok')",
}
import subprocess
for name, code in packages.items():
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True)
    status = r.stdout.strip() if r.returncode == 0 else f"MISSING: {r.stderr.strip()[:60]}"
    line = f"  {name:12s}: {status}"
    results.append(line)
    print(line, flush=True)

with open(LOG, "w") as f:
    f.write("\n".join(results))
print(f"\nLog written: {LOG}")
