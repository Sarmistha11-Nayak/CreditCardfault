"""
generate_pptx.py
================
Generates the final academic PowerPoint presentation for CMP 23-21.
Run standalone:   python generate_pptx.py
Or via run_all.py automatically after training.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
OUT_PATH    = os.path.join(BASE_DIR, "outputs", "CMP_23_21_Presentation.pptx")

# ── Colour palette ────────────────────────────────────────────────────────────
DARK_BLUE   = RGBColor(0x1F, 0x39, 0x64)   # #1F3964
ACCENT_BLUE = RGBColor(0x2E, 0x74, 0xB5)   # #2E74B5
ORANGE      = RGBColor(0xED, 0x7D, 0x31)   # #ED7D31
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY  = RGBColor(0xF2, 0xF2, 0xF2)
DARK_GRAY   = RGBColor(0x40, 0x40, 0x40)
GREEN       = RGBColor(0x37, 0x86, 0x10)   # #378610


def _set_bg(slide, r, g, b):
    """Fill slide background with solid RGB colour."""
    from pptx.oxml.ns import qn
    from lxml import etree
    bg   = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(r, g, b)


def _add_textbox(slide, text, left, top, width, height,
                 font_size=18, bold=False, color=WHITE,
                 align=PP_ALIGN.LEFT, italic=False, wrap=True):
    txBox = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf  = txBox.text_frame
    tf.word_wrap = wrap
    p   = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(font_size)
    run.font.bold  = bold
    run.font.color.rgb = color
    run.font.italic = italic
    return txBox


def _add_rect(slide, left, top, width, height, fill_rgb, line_rgb=None):
    from pptx.util import Inches
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(*fill_rgb)
    if line_rgb:
        shape.line.color.rgb = RGBColor(*line_rgb)
    else:
        shape.line.fill.background()
    return shape


def _add_image_safe(slide, fname, left, top, width, height=None):
    path = os.path.join(FIGURES_DIR, fname)
    if not os.path.exists(path):
        return
    if height:
        slide.shapes.add_picture(path, Inches(left), Inches(top),
                                 Inches(width), Inches(height))
    else:
        slide.shapes.add_picture(path, Inches(left), Inches(top),
                                 Inches(width))


# ─────────────────────────────────────────────────────────────────────────────
def build_pptx(all_results=None, best_model_name=None):
    """Build the full presentation and return the output path."""

    # If called standalone, load results from JSON
    if all_results is None:
        from src.utils import load_results
        data          = load_results()
        all_results   = data.get("model_results", [])
        best_model_name = data.get("best_model", "XGBoost + SMOTE")

    prs = Presentation()
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]   # completely blank

    # ── Slide 1: Title Slide ─────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0x1F, 0x39, 0x64)

    # accent bar
    _add_rect(s, 0, 0, 13.33, 0.08, (0xED, 0x7D, 0x31))
    _add_rect(s, 0, 7.42, 13.33, 0.08, (0xED, 0x7D, 0x31))

    _add_textbox(s, "💳  Credit Card Default Prediction",
                 0.5, 1.6, 12.3, 1.2, font_size=38, bold=True,
                 color=WHITE, align=PP_ALIGN.CENTER)
    _add_textbox(s, "Using Machine Learning to Identify At-Risk Customers",
                 0.5, 2.85, 12.3, 0.8, font_size=22, bold=False,
                 color=RGBColor(0xBD, 0xD7, 0xEE), align=PP_ALIGN.CENTER)

    # divider line
    _add_rect(s, 3.5, 3.75, 6.33, 0.04, (0xED, 0x7D, 0x31))

    _add_textbox(s, "CMP 23-21  |  Major Project  |  2023–24",
                 0.5, 4.0, 12.3, 0.5, font_size=16,
                 color=RGBColor(0xBD, 0xD7, 0xEE), align=PP_ALIGN.CENTER)
    _add_textbox(s, "Department of Computer Science & Engineering",
                 0.5, 4.55, 12.3, 0.5, font_size=14, italic=True,
                 color=RGBColor(0x9D, 0xC3, 0xE6), align=PP_ALIGN.CENTER)

    # dataset stat boxes
    for i, (label, val) in enumerate([
        ("Dataset Size", "30,000 Records"),
        ("Models Compared", "4 Classifiers"),
        ("Best ROC-AUC", "0.7932"),
    ]):
        x = 1.3 + i * 3.7
        _add_rect(s, x, 5.5, 3.2, 1.3, (0x2E, 0x74, 0xB5))
        _add_textbox(s, val,   x, 5.55, 3.2, 0.55, font_size=20, bold=True,
                     color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s, label, x, 6.1,  3.2, 0.5, font_size=13,
                     color=RGBColor(0xBD, 0xD7, 0xEE), align=PP_ALIGN.CENTER)

    # ── Slide 2: Agenda ───────────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xF2, 0xF2, 0xF2)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Agenda", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE, align=PP_ALIGN.LEFT)

    items = [
        ("01", "Problem Statement & Motivation"),
        ("02", "Dataset Description"),
        ("03", "Methodology & Preprocessing"),
        ("04", "Machine Learning Models"),
        ("05", "Evaluation Results & Comparison"),
        ("06", "Streamlit Web Application"),
        ("07", "Conclusions & Future Scope"),
    ]
    for idx, (num, title) in enumerate(items):
        row = idx % 4
        col = idx // 4
        x = 0.5 + col * 6.6
        y = 1.35 + row * 1.45
        _add_rect(s, x, y, 0.65, 0.65, (0x2E, 0x74, 0xB5))
        _add_textbox(s, num, x, y + 0.06, 0.65, 0.55,
                     font_size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s, title, x + 0.75, y + 0.08, 5.7, 0.55,
                     font_size=16, color=DARK_GRAY, align=PP_ALIGN.LEFT)

    # ── Slide 3: Problem Statement ────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xFF, 0xFF, 0xFF)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Problem Statement", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    _add_textbox(s,
        "Credit card default poses a major financial risk for banks. "
        "When customers fail to pay their monthly bills without warning, "
        "it results in Non-Performing Assets (NPAs) and significant losses.",
        0.5, 1.25, 12.3, 1.2, font_size=17, color=DARK_GRAY)

    _add_textbox(s, "Why Machine Learning?", 0.5, 2.55, 12.3, 0.5,
                 font_size=20, bold=True, color=DARK_BLUE)

    bullets = [
        "Traditional risk models are slow, manual, and inconsistent",
        "ML can process 30,000+ records in seconds with high accuracy",
        "Enables proactive intervention — credit limit adjustment, payment restructuring",
        "Objective, data-driven classification removes human bias",
        "Taiwan's 2006 credit card crisis shows the real-world cost of not predicting defaults",
    ]
    for i, b in enumerate(bullets):
        _add_rect(s, 0.5, 3.1 + i * 0.75, 0.3, 0.3, (0xED, 0x7D, 0x31))
        _add_textbox(s, b, 0.95, 3.05 + i * 0.75, 11.8, 0.6,
                     font_size=15, color=DARK_GRAY)

    # ── Slide 4: Dataset Description ──────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xF2, 0xF2, 0xF2)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Dataset Description", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    # stats row
    stats = [
        ("30,000", "Records"),
        ("23", "Features Used"),
        ("22.1%", "Default Rate"),
        ("0", "Missing Values"),
    ]
    for i, (val, lbl) in enumerate(stats):
        x = 0.4 + i * 3.2
        _add_rect(s, x, 1.2, 3.0, 1.4, (0x2E, 0x74, 0xB5))
        _add_textbox(s, val, x, 1.25, 3.0, 0.75,
                     font_size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s, lbl, x, 2.0, 3.0, 0.5,
                     font_size=13, color=RGBColor(0xBD, 0xD7, 0xEE),
                     align=PP_ALIGN.CENTER)

    _add_textbox(s, "Key Feature Groups:", 0.5, 2.8, 12.3, 0.5,
                 font_size=18, bold=True, color=DARK_BLUE)

    feat_groups = [
        ("Demographics", "LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE"),
        ("Repayment Status", "PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6  (Apr–Sep 2005)"),
        ("Bill Amounts",     "BILL_AMT1–6  (monthly statement amounts in NT$)"),
        ("Payment Amounts",  "PAY_AMT1–6  (monthly actual payments in NT$)"),
        ("Target Variable",  "default payment next month  (0 = No Default, 1 = Default)"),
    ]
    for i, (grp, desc) in enumerate(feat_groups):
        y = 3.3 + i * 0.72
        _add_rect(s, 0.5, y + 0.05, 2.5, 0.48, (0x1F, 0x39, 0x64))
        _add_textbox(s, grp, 0.5, y + 0.05, 2.5, 0.48,
                     font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s, desc, 3.15, y + 0.07, 9.9, 0.5,
                     font_size=13, color=DARK_GRAY)

    # ── Slide 5: EDA Charts ────────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xFF, 0xFF, 0xFF)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Exploratory Data Analysis", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    _add_image_safe(s, "class_distribution.png",         0.3, 1.2, 6.0, 2.9)
    _add_image_safe(s, "eda_default_rate_by_pay0.png",   6.5, 1.2, 6.5, 2.9)
    _add_image_safe(s, "eda_avg_bill_vs_payment.png",    0.3, 4.3, 6.0, 2.9)
    _add_image_safe(s, "eda_age_distribution.png",       6.5, 4.3, 6.5, 2.9)

    # ── Slide 6: Correlation Heatmap ──────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xF2, 0xF2, 0xF2)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Feature Correlation Heatmap", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)
    _add_image_safe(s, "eda_correlation_heatmap.png", 1.0, 1.2, 11.0, 6.0)

    # ── Slide 7: Methodology ──────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xFF, 0xFF, 0xFF)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Methodology & Preprocessing", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    steps = [
        ("1", "Load Dataset",     "30,000 records from UCI Taiwan Credit Card Default (header=1)"),
        ("2", "Validate Data",    "Check shape, nulls, dtypes — all 25 columns confirmed"),
        ("3", "Drop ID Column",   "Remove non-predictive identifier column"),
        ("4", "Feature Split",    "X = 23 features,  y = 'default payment next month'"),
        ("5", "80/20 Split",      "Stratified train-test split  (random_state=42)"),
        ("6", "StandardScaler",   "Fit on train set only — applied transform to test (no leakage)"),
        ("7", "SMOTE",            "Synthetic Minority Oversampling: 5,310 → 18,690 defaulters for XGBoost"),
    ]
    for i, (num, title, detail) in enumerate(steps):
        y = 1.25 + i * 0.86
        _add_rect(s, 0.3, y, 0.55, 0.6, (0xED, 0x7D, 0x31))
        _add_textbox(s, num, 0.3, y + 0.05, 0.55, 0.55,
                     font_size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s, title, 1.0, y + 0.02, 3.0, 0.35,
                     font_size=15, bold=True, color=DARK_BLUE)
        _add_textbox(s, detail, 4.1, y + 0.06, 9.0, 0.55,
                     font_size=13, color=DARK_GRAY)

    # ── Slide 8: Models ───────────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xF2, 0xF2, 0xF2)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Machine Learning Models", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    models_info = [
        ("Logistic Regression",
         "Baseline linear classifier\nmax_iter=1000, random_state=42\nNo SMOTE",
         (0x2E, 0x74, 0xB5)),
        ("Decision Tree",
         "Gini criterion, max_depth=7\nmin_samples_split=10, random_state=50\nNo SMOTE",
         (0x37, 0x86, 0x10)),
        ("Random Forest",
         "80 estimators, gini criterion\nmax_depth=7, random_state=50\nNo SMOTE",
         (0xED, 0x7D, 0x31)),
        ("XGBoost + SMOTE ★",
         "200 estimators, max_depth=5\nlearning_rate=0.05, eval_metric=logloss\nTrained on SMOTE data",
         (0xC0, 0x00, 0x00)),
    ]
    for i, (name, params, color) in enumerate(models_info):
        x = 0.3 + i * 3.25
        _add_rect(s, x, 1.25, 3.05, 5.9, color)
        _add_textbox(s, name, x, 1.3, 3.05, 0.8,
                     font_size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s, params, x, 2.2, 3.05, 3.0,
                     font_size=13, color=WHITE, align=PP_ALIGN.CENTER)

    # ── Slide 9: Results Table ────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xFF, 0xFF, 0xFF)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Evaluation Results", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    # Table header
    cols_x  = [0.3, 2.8, 4.7, 6.2, 7.7, 9.3, 11.0]
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Rank"]
    _add_rect(s, 0.3, 1.2, 12.8, 0.55, (0x1F, 0x39, 0x64))
    for j, (hdr, x) in enumerate(zip(headers, cols_x)):
        w = cols_x[j+1] - x - 0.05 if j < len(cols_x)-1 else 1.5
        _add_textbox(s, hdr, x, 1.22, w, 0.5,
                     font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    # Use actual training results
    results_map = {r["model"]: r for r in all_results}
    order = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost + SMOTE"]
    # sort by roc_auc descending for rank
    sorted_by_auc = sorted(all_results, key=lambda r: r.get("roc_auc", 0), reverse=True)
    ranks = {r["model"]: i+1 for i, r in enumerate(sorted_by_auc)}

    for row_i, model_name in enumerate(order):
        r   = results_map.get(model_name, {})
        y   = 1.8 + row_i * 0.88
        bg  = (0xE9, 0xF2, 0xFF) if row_i % 2 == 0 else (0xFF, 0xFF, 0xFF)
        is_best = (model_name == best_model_name)
        if is_best:
            bg = (0xFF, 0xEB, 0xCD)
        _add_rect(s, 0.3, y, 12.8, 0.8, bg)
        row_vals = [
            model_name + (" ★" if is_best else ""),
            f"{r.get('accuracy',0)*100:.2f}%",
            f"{r.get('precision',0):.4f}",
            f"{r.get('recall',0):.4f}",
            f"{r.get('f1',0):.4f}",
            f"{r.get('roc_auc',0):.4f}",
            f"#{ranks.get(model_name,'—')}",
        ]
        for j, (val, x) in enumerate(zip(row_vals, cols_x)):
            w   = cols_x[j+1] - x - 0.05 if j < len(cols_x)-1 else 1.5
            clr = RGBColor(0xC0, 0x00, 0x00) if is_best else DARK_GRAY
            _add_textbox(s, val, x, y + 0.08, w, 0.65,
                         font_size=13 if j > 0 else 12,
                         bold=is_best, color=clr, align=PP_ALIGN.CENTER)

    _add_textbox(s, f"★ Best Model: {best_model_name}  (highest ROC-AUC)",
                 0.5, 5.45, 12.3, 0.5, font_size=15, bold=True,
                 color=RGBColor(0xC0, 0x00, 0x00), align=PP_ALIGN.CENTER)

    # ── Slide 10: Model Comparison Chart ──────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xF2, 0xF2, 0xF2)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Model Performance Comparison", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)
    _add_image_safe(s, "model_comparison.png", 0.5, 1.2, 12.3, 6.0)

    # ── Slide 11: ROC Curves ──────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xFF, 0xFF, 0xFF)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "ROC Curves — All Models", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)
    _add_image_safe(s, "roc_curves.png", 0.8, 1.2, 11.5, 6.0)

    # ── Slide 12: Confusion Matrices ──────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xF2, 0xF2, 0xF2)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Confusion Matrices", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    cm_files = [
        ("confusion_matrix_Logistic_Regression.png", "Logistic Regression"),
        ("confusion_matrix_Decision_Tree.png",        "Decision Tree"),
        ("confusion_matrix_Random_Forest.png",        "Random Forest"),
        ("confusion_matrix_XGBoost_plus_SMOTE.png",   "XGBoost + SMOTE"),
    ]
    positions = [(0.3, 1.2), (6.7, 1.2), (0.3, 4.25), (6.7, 4.25)]
    for (fname, lbl), (x, y) in zip(cm_files, positions):
        _add_image_safe(s, fname, x, y, 5.9, 2.8)
        _add_textbox(s, lbl, x, y + 2.85, 5.9, 0.35,
                     font_size=12, color=DARK_GRAY, align=PP_ALIGN.CENTER)

    # ── Slide 13: Feature Importance ─────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xFF, 0xFF, 0xFF)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Feature Importances — XGBoost + SMOTE", 0.5, 0.15, 12.3, 0.8,
                 font_size=28, bold=True, color=WHITE)
    _add_image_safe(s, "feature_importance_XGBoost_plus_SMOTE.png", 0.5, 1.15, 12.3, 6.1)

    # ── Slide 14: Streamlit App ───────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xF2, 0xF2, 0xF2)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Streamlit Web Application", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    pages = [
        ("🏠 Home",            "Project overview, objectives, workflow, class distribution"),
        ("🔮 Predict Default", "Interactive form — enter customer data, get instant prediction + probability gauge"),
        ("📊 EDA",             "Dataset stats, sample records, all EDA charts"),
        ("📈 Model Performance","Metrics table, model comparison, ROC curves, confusion matrices, feature importances"),
        ("ℹ️ About",           "Methodology, tech stack, dataset info, limitations, future scope"),
    ]
    _add_textbox(s, "5 Navigation Pages:", 0.5, 1.2, 12.3, 0.5,
                 font_size=18, bold=True, color=DARK_BLUE)

    for i, (page, desc) in enumerate(pages):
        y = 1.8 + i * 1.0
        _add_rect(s, 0.4, y, 3.0, 0.75, (0x2E, 0x74, 0xB5))
        _add_textbox(s, page, 0.4, y + 0.05, 3.0, 0.65,
                     font_size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_textbox(s, desc, 3.55, y + 0.1, 9.5, 0.65,
                     font_size=14, color=DARK_GRAY)

    _add_textbox(s, "Launch command:  streamlit run app/app.py  →  http://localhost:8501",
                 0.5, 7.0, 12.3, 0.4, font_size=13, italic=True,
                 color=ACCENT_BLUE, align=PP_ALIGN.CENTER)

    # ── Slide 15: Conclusion ──────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0xFF, 0xFF, 0xFF)
    _add_rect(s, 0, 0, 13.33, 1.1, (0x1F, 0x39, 0x64))
    _add_textbox(s, "Conclusions & Future Scope", 0.5, 0.15, 12.3, 0.8,
                 font_size=30, bold=True, color=WHITE)

    _add_textbox(s, "Key Findings:", 0.5, 1.2, 6.2, 0.45,
                 font_size=18, bold=True, color=DARK_BLUE)
    conclusions = [
        f"XGBoost + SMOTE is the best model (ROC-AUC = 0.7932, Recall = 54.59%)",
        "SMOTE significantly improved recall for the minority (default) class",
        "PAY_0 (most recent payment status) is the strongest predictor of default",
        "All models achieve ~81-82% accuracy on the imbalanced test set",
        "Deployed as a fully functional Streamlit web application",
    ]
    for i, c in enumerate(conclusions):
        _add_rect(s, 0.5, 1.72 + i * 0.72, 0.28, 0.28, (0x37, 0x86, 0x10))
        _add_textbox(s, c, 0.9, 1.67 + i * 0.72, 5.7, 0.65,
                     font_size=13, color=DARK_GRAY)

    _add_textbox(s, "Future Scope:", 7.1, 1.2, 5.9, 0.45,
                 font_size=18, bold=True, color=DARK_BLUE)
    future = [
        "SHAP values for individual prediction explanations",
        "Hyperparameter tuning (GridSearchCV / Optuna)",
        "Engineered features: PAYMENT_RATIO, DELAY_COUNT",
        "Ensemble stacking for improved performance",
        "Cloud deployment (Streamlit Cloud / AWS)",
        "Real-time data pipeline integration",
    ]
    for i, f in enumerate(future):
        _add_rect(s, 7.1, 1.72 + i * 0.72, 0.28, 0.28, (0xED, 0x7D, 0x31))
        _add_textbox(s, f, 7.5, 1.67 + i * 0.72, 5.6, 0.65,
                     font_size=13, color=DARK_GRAY)

    # ── Slide 16: Thank You ───────────────────────────────────────────────────
    s = prs.slides.add_slide(blank_layout)
    _set_bg(s, 0x1F, 0x39, 0x64)
    _add_rect(s, 0, 0, 13.33, 0.08, (0xED, 0x7D, 0x31))
    _add_rect(s, 0, 7.42, 13.33, 0.08, (0xED, 0x7D, 0x31))

    _add_textbox(s, "Thank You", 0.5, 2.0, 12.3, 1.2,
                 font_size=52, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    _add_textbox(s, "Credit Card Default Prediction  |  CMP 23-21",
                 0.5, 3.3, 12.3, 0.6, font_size=20,
                 color=RGBColor(0xBD, 0xD7, 0xEE), align=PP_ALIGN.CENTER)
    _add_rect(s, 4.0, 4.1, 5.33, 0.04, (0xED, 0x7D, 0x31))
    _add_textbox(s, "Department of Computer Science & Engineering  |  2023–24",
                 0.5, 4.2, 12.3, 0.5, font_size=15, italic=True,
                 color=RGBColor(0x9D, 0xC3, 0xE6), align=PP_ALIGN.CENTER)
    _add_textbox(s, "Questions & Discussion",
                 0.5, 5.2, 12.3, 0.6, font_size=22, bold=True,
                 color=RGBColor(0xED, 0x7D, 0x31), align=PP_ALIGN.CENTER)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    prs.save(OUT_PATH)
    print(f"[generate_pptx] Saved → {OUT_PATH}")
    return OUT_PATH


if __name__ == "__main__":
    build_pptx()
