"""Diagnose dataset structure."""
import pandas as pd, os, json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "default_credit_card.xls")
LOG_PATH  = os.path.join(BASE_DIR, "diag.log")

lines = []
def log(msg=""): lines.append(str(msg)); print(msg, flush=True); open(LOG_PATH,"w").write("\n".join(lines))

# Try different header rows
for h in [0, 1, 2]:
    try:
        df = pd.read_excel(DATA_PATH, header=h)
        log(f"header={h}: shape={df.shape}  cols[:5]={list(df.columns[:5])}")
    except Exception as e:
        log(f"header={h}: ERROR {e}")

# Check the original file too
ORIG = os.path.join(BASE_DIR, "Copy of default of credit card clients.xls")
if os.path.exists(ORIG):
    for h in [0, 1]:
        try:
            df = pd.read_excel(ORIG, header=h)
            log(f"ORIGINAL header={h}: shape={df.shape}  cols[:5]={list(df.columns[:5])}")
        except Exception as e:
            log(f"ORIGINAL header={h}: ERROR {e}")
