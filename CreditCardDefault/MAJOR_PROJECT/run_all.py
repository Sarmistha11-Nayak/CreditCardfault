"""
run_all.py  —  One-shot setup script for CMP 23-21 Major Project
================================================================
Run this ONCE from the project root:

    python run_all.py

What it does:
  1. Installs all required packages
  2. Trains all 4 ML models and saves best model + scaler
  3. Generates all EDA and evaluation figures
  4. Creates the PowerPoint presentation (outputs/CMP_23_21_Presentation.pptx)
  5. Creates the project report DOCX (outputs/CMP_23_21_Report.docx)
  6. Prints instructions to launch the Streamlit app
"""

import subprocess
import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Step 1: Install dependencies ─────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Installing dependencies...")
print("=" * 60)
packages = [
    "pandas", "numpy", "scikit-learn", "xgboost",
    "imbalanced-learn", "matplotlib", "seaborn",
    "streamlit", "joblib", "xlrd", "openpyxl",
    "Pillow", "python-pptx", "python-docx",
]
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "--quiet"] + packages
)
print("Dependencies installed.\n")

# ── Step 2: Train models ──────────────────────────────────────────────────────
print("=" * 60)
print("STEP 2: Training models...")
print("=" * 60)
import importlib, sys as _sys
if BASE_DIR not in _sys.path:
    _sys.path.insert(0, BASE_DIR)

from src.train_model import train_all
trained_models, all_results, best_model_name, feature_names = train_all()
print()

# ── Step 3: Generate PowerPoint ───────────────────────────────────────────────
print("=" * 60)
print("STEP 3: Generating PowerPoint presentation...")
print("=" * 60)
from generate_pptx import build_pptx
pptx_path = build_pptx(all_results, best_model_name)
print(f"PowerPoint saved: {pptx_path}\n")

# ── Step 4: Generate DOCX report ─────────────────────────────────────────────
print("=" * 60)
print("STEP 4: Generating project report (DOCX)...")
print("=" * 60)
from generate_docx import build_docx
docx_path = build_docx(all_results, best_model_name)
print(f"DOCX report saved: {docx_path}\n")

# ── Done ─────────────────────────────────────────────────────────────────────
print("=" * 60)
print("ALL DONE!")
print("=" * 60)
print()
print("To launch the web application, run:")
print()
print("    streamlit run app/app.py")
print()
print("Then open:  http://localhost:8501")
print()
print("Outputs:")
print(f"  Models    → models/")
print(f"  Figures   → outputs/figures/")
print(f"  Results   → outputs/results/model_results.json")
print(f"  PowerPoint→ {pptx_path}")
print(f"  Report    → {docx_path}")
