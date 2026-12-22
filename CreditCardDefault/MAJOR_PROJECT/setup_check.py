"""Setup check and auto-install script."""
import subprocess, sys, os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "setup_check.log")

packages = [
    "pandas", "numpy", "scikit-learn", "xgboost",
    "imbalanced-learn", "matplotlib", "seaborn",
    "streamlit", "joblib", "xlrd", "openpyxl",
    "Pillow", "python-pptx", "python-docx",
]

lines = []
lines.append("=== INSTALL CHECK ===")
for pkg in packages:
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", pkg, "--quiet"],
        capture_output=True, text=True
    )
    status = "OK" if r.returncode == 0 else f"FAIL: {r.stderr.strip()[:80]}"
    lines.append(f"  {pkg}: {status}")

lines.append("\n=== IMPORT CHECK ===")
checks = {
    "pandas":       "import pandas as pd; print(pd.__version__)",
    "numpy":        "import numpy as np; print(np.__version__)",
    "sklearn":      "import sklearn; print(sklearn.__version__)",
    "xgboost":      "import xgboost; print(xgboost.__version__)",
    "imblearn":     "import imblearn; print(imblearn.__version__)",
    "matplotlib":   "import matplotlib; print(matplotlib.__version__)",
    "seaborn":      "import seaborn; print(seaborn.__version__)",
    "streamlit":    "import streamlit; print(streamlit.__version__)",
    "joblib":       "import joblib; print(joblib.__version__)",
    "xlrd":         "import xlrd; print(xlrd.__version__)",
    "pptx":         "import pptx; print(pptx.__version__)",
    "docx":         "import docx; print('ok')",
}
all_ok = True
for name, code in checks.items():
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode == 0:
        lines.append(f"  {name}: {r.stdout.strip()}")
    else:
        lines.append(f"  {name}: MISSING — {r.stderr.strip()[:100]}")
        all_ok = False

lines.append(f"\nALL_PACKAGES_OK: {all_ok}")

output = "\n".join(lines)
with open(LOG_PATH, "w") as f:
    f.write(output)
print(output)
