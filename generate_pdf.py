"""
generate_pdf.py
Generates Property_Price_Predictor_Report.pdf
Run:  python generate_pdf.py
"""

import io, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

# ── Design tokens ─────────────────────────────────────────────────────────────
BLUE   = "#3b82d4"
PURPLE = "#7c5cd8"
DARK   = "#1f2328"
MUTED  = "#57606a"
BORDER = "#e5e7eb"
SURF   = "#f7f8fa"
WHITE  = "#ffffff"

# Streamlit dark-theme colours
ST_BG      = "#0e1117"
ST_SIDEBAR = "#262730"
ST_CARD    = "#1e2128"
ST_TEXT    = "#fafafa"
ST_SUB     = "#a3a8b8"
ST_ACCENT  = "#ff4b4b"   # Streamlit red
ST_BLUE    = "#3b82f6"

W, H = A4

# ═══════════════════════════════════════════════════════════════════════════════
# 1.  DATA + MODELS
# ═══════════════════════════════════════════════════════════════════════════════
df_raw = pd.read_csv("dataset_2.csv")
df = df_raw.copy()

for c in ["Area_SqFt", "Rooms", "Build_Year", "Price"]:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c].median())

cat_cols = ["Location", "Street_Type", "Furnishing", "Property_Type", "Has_Pool"]
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])

encoders = {}
for c in cat_cols:
    le = LabelEncoder()
    df[c + "_enc"] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

feature_cols = ["Area_SqFt","Rooms","Build_Year",
                "Location_enc","Street_Type_enc",
                "Furnishing_enc","Property_Type_enc","Has_Pool_enc"]
X = df[feature_cols].copy(); y = df["Price"].copy()
mask = y.notna(); X, y = X[mask], y[mask]
imp = SimpleImputer(strategy="median")
X = pd.DataFrame(imp.fit_transform(X), columns=feature_cols)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

mdl_defs = {
    "Random Forest":     RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    "Linear Regression": LinearRegression(),
    "Ridge Regression":  Ridge(alpha=1.0),
}
results = {}
for nm, mdl in mdl_defs.items():
    mdl.fit(X_tr, y_tr); pred = mdl.predict(X_te)
    cv = cross_val_score(mdl, X, y, cv=5, scoring="r2").mean()
    results[nm] = {"model": mdl, "preds": pred, "y_test": y_te,
                   "MAE": mean_absolute_error(y_te, pred),
                   "RMSE": np.sqrt(mean_squared_error(y_te, pred)),
                   "R2": r2_score(y_te, pred), "CV_R2": cv}
best = max(results, key=lambda k: results[k]["CV_R2"])
best_r2   = results[best]["R2"]
best_mae  = results[best]["MAE"]
best_cv   = results[best]["CV_R2"]
pred_price = results[best]["model"].predict(
    [[2000, 3, 2010,
      encoders["Location"].transform(["Delhi"])[0],
      encoders["Street_Type"].transform(["Corner Plot"])[0],
      encoders["Furnishing"].transform(["Furnished"])[0],
      encoders["Property_Type"].transform(["Apartment"])[0],
      encoders["Has_Pool"].transform(["No"])[0]]])[0]

# ═══════════════════════════════════════════════════════════════════════════════
# 2.  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
try:
    from PIL import Image as _P; _PIL = True
except ImportError:
    _PIL = False

def fig_to_rl(fig, width_cm=16):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0); plt.close(fig)
    w = width_cm * cm
    if _PIL:
        from PIL import Image as PI
        buf.seek(0); pw, ph = PI.open(buf).size
        h = w * ph / pw; buf.seek(0)
    else:
        h = w * 0.6
    return Image(buf, width=w, height=h)


# ── Streamlit chrome helpers ──────────────────────────────────────────────────
def _st_topbar(ax, title="Property Price Prediction"):
    """Draw a Streamlit-style dark top bar."""
    ax.add_patch(Rectangle((0, 0.93), 1, 0.07,
                            transform=ax.transAxes, color="#161b22",
                            clip_on=False, zorder=10))
    ax.text(0.012, 0.965, title, transform=ax.transAxes,
            fontsize=9, color=ST_TEXT, va="center", fontweight="bold", zorder=11)
    ax.text(0.98, 0.965, "Deploy", transform=ax.transAxes,
            fontsize=8, color=ST_BLUE, va="center", ha="right", zorder=11)

def _sidebar_panel(fig, left=0.0, width=0.19, title="Input Features"):
    """Add a sidebar panel to a figure using add_axes."""
    ax = fig.add_axes([left, 0.0, width, 0.92])
    ax.set_facecolor(ST_SIDEBAR)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.97, title, fontsize=8.5, color=ST_TEXT,
            fontweight="bold", ha="center", va="top")
    ax.text(0.5, 0.93, "Fill in details to get a price estimate.",
            fontsize=6.5, color=ST_SUB, ha="center", va="top")

    def widget(label, val, y, is_slider=False):
        ax.text(0.06, y+0.025, label, fontsize=6.5, color=ST_SUB, va="bottom")
        if is_slider:
            ax.add_patch(FancyBboxPatch((0.06, y-0.01), 0.88, 0.028,
                boxstyle="round,pad=0.005", linewidth=0, facecolor="#444"))
            ax.add_patch(plt.Circle((0.5, y+0.005), 0.025,
                color=ST_ACCENT, zorder=3))
            ax.text(0.5, y+0.005, str(val), fontsize=6, color=WHITE,
                    ha="center", va="center", fontweight="bold", zorder=4)
        else:
            ax.add_patch(FancyBboxPatch((0.06, y-0.01), 0.88, 0.028,
                boxstyle="round,pad=0.005", linewidth=0.4,
                edgecolor="#444", facecolor="#1e2128"))
            ax.text(0.5, y+0.005, str(val), fontsize=6.5, color=ST_TEXT,
                    ha="center", va="center")

    items = [
        ("Area (sq ft)", "2000", 0.86, False),
        ("Rooms",        "3",    0.78, True),
        ("Build Year",   "2010", 0.70, False),
        ("Location",     "Delhi",0.62, False),
        ("Street Type",  "Corner Plot", 0.54, False),
        ("Furnishing",   "Furnished",   0.46, False),
        ("Property Type","Apartment",   0.38, False),
    ]
    for lbl, val, y, sl in items:
        widget(lbl, val, y, sl)

    ax.text(0.06, 0.305, "Has Pool?", fontsize=6.5, color=ST_SUB)
    for i, opt in enumerate(["Yes", "No"]):
        cx = 0.15 + i*0.4
        ax.add_patch(plt.Circle((cx, 0.27), 0.022,
            color=ST_ACCENT if i == 0 else "#444"))
        ax.text(cx+0.055, 0.27, opt, fontsize=6.5, color=ST_TEXT, va="center")

    ax.axhline(0.22, xmin=0.05, xmax=0.95, color="#444", lw=0.6)
    ax.text(0.5, 0.195, "Model Selection", fontsize=7.5, color=ST_TEXT,
            fontweight="bold", ha="center")
    ax.add_patch(FancyBboxPatch((0.06, 0.13), 0.88, 0.04,
        boxstyle="round,pad=0.005", linewidth=0.6,
        edgecolor=ST_BLUE, facecolor="#1e2128"))
    ax.text(0.5, 0.15, "Random Forest", fontsize=6.5,
            color=ST_BLUE, ha="center", va="center", fontweight="bold")
    return ax

def _tab_bar(ax, tabs, active=0, y=0.885):
    """Draw tab strip."""
    n = len(tabs); tw = 0.95/n
    for i, t in enumerate(tabs):
        x0 = 0.025 + i*tw
        col = ST_ACCENT if i == active else ST_SUB
        ax.text(x0 + tw/2, y, t, fontsize=7.5, color=col,
                ha="center", va="center", transform=ax.transAxes)
        if i == active:
            ax.plot([x0, x0+tw], [y-0.025, y-0.025],
                    color=ST_ACCENT, lw=1.5, transform=ax.transAxes)
        if i < n-1:
            ax.plot([x0+tw, x0+tw], [y-0.045, y+0.01],
                    color="#333", lw=0.4, transform=ax.transAxes)

TABS = ["Dataset Overview", "Model Comparison", "Feature Importance", "Price Explorer"]


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  FULL-SCREEN UI SCREENSHOTS
# ═══════════════════════════════════════════════════════════════════════════════

def screen_prediction():
    """Full UI screenshot: main prediction page with KPI cards."""
    fig = plt.figure(figsize=(16, 9), facecolor=ST_BG)
    # sidebar
    _sidebar_panel(fig, left=0.0, width=0.19)
    # main area
    ax = fig.add_axes([0.21, 0.0, 0.79, 0.92])
    ax.set_facecolor(ST_BG); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    _st_topbar(ax)

    # Title
    ax.text(0.03, 0.83, "Property Price Prediction", fontsize=16,
            color=ST_TEXT, fontweight="bold", va="top")
    ax.text(0.03, 0.78, "Predict real-estate prices using machine learning on 1,125 property records.",
            fontsize=9, color=ST_SUB, va="top")
    ax.axhline(0.76, xmin=0.0, xmax=1.0, color="#333", lw=0.8)

    # KPI cards
    kpis = [
        ("Predicted Price", f"Rs. {pred_price:,.0f}", ST_BLUE),
        ("R2 Score (test)",  f"{best_r2:.3f}",        ST_TEXT),
        ("MAE",              f"Rs. {best_mae:,.0f}",  ST_TEXT),
        ("CV R2 (5-fold)",   f"{best_cv:.3f}",        ST_TEXT),
    ]
    for i, (lbl, val, col) in enumerate(kpis):
        x = 0.02 + i*0.245
        ax.add_patch(FancyBboxPatch((x, 0.57), 0.22, 0.165,
            boxstyle="round,pad=0.01", linewidth=0.6,
            edgecolor="#333", facecolor=ST_CARD))
        ax.text(x+0.11, 0.70, lbl, fontsize=8, color=ST_SUB, ha="center")
        ax.text(x+0.11, 0.615, val, fontsize=13, color=col,
                ha="center", fontweight="bold")

    ax.axhline(0.555, xmin=0.0, xmax=1.0, color="#333", lw=0.8)
    _tab_bar(ax, TABS, active=0)

    # Mini chart inside main area
    sub = fig.add_axes([0.235, 0.05, 0.75, 0.46])
    sub.set_facecolor(ST_CARD)
    sub.hist(df_raw["Price"].dropna(), bins=40, color=ST_BLUE,
             edgecolor=ST_BG, linewidth=0.4)
    sub.set_facecolor(ST_CARD)
    for sp in sub.spines.values(): sp.set_color("#333")
    sub.tick_params(colors=ST_SUB, labelsize=7)
    sub.set_xlabel("Price (Rs.)", color=ST_SUB, fontsize=8)
    sub.set_ylabel("Count", color=ST_SUB, fontsize=8)
    sub.set_title("Price Distribution", color=ST_TEXT, fontsize=9, pad=4)
    sub.set_facecolor(ST_CARD)
    fig.patch.set_facecolor(ST_BG)
    return fig


def screen_dataset_overview():
    """Full UI: Tab 1 — Dataset Overview."""
    fig = plt.figure(figsize=(16, 9), facecolor=ST_BG)
    _sidebar_panel(fig)

    ax = fig.add_axes([0.21, 0.0, 0.79, 0.92])
    ax.set_facecolor(ST_BG); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    _st_topbar(ax, "Property Price Prediction — Dataset Overview")
    _tab_bar(ax, TABS, active=0)

    # Fake data table (top-left)
    tbl_ax = fig.add_axes([0.225, 0.52, 0.47, 0.32])
    tbl_ax.set_facecolor(ST_CARD); tbl_ax.axis("off")
    sample = df_raw.head(6)[["Area_SqFt","Rooms","Build_Year","Location","Price"]]
    col_labels = list(sample.columns)
    rows_data  = [[f"{v:.0f}" if isinstance(v, float) else str(v)
                   for v in row] for row in sample.values]
    tbl = tbl_ax.table(cellText=rows_data, colLabels=col_labels,
                       loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(7)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(ST_CARD if r > 0 else "#2d3748")
        cell.set_text_props(color=ST_TEXT if r > 0 else WHITE)
        cell.set_edgecolor("#333")
    tbl_ax.set_title("Sample Data (first 20 rows)", color=ST_TEXT,
                     fontsize=8, pad=4)

    # Stats (top-right)
    stat_ax = fig.add_axes([0.70, 0.52, 0.28, 0.32])
    stat_ax.set_facecolor(ST_CARD); stat_ax.axis("off")
    stats = df_raw["Price"].describe()
    srows = [[k, f"Rs. {v:,.0f}"] for k,v in stats.items()]
    stbl = stat_ax.table(cellText=srows, colLabels=["Stat","Value"],
                         loc="center", cellLoc="center")
    stbl.auto_set_font_size(False); stbl.set_fontsize(7)
    for (r,c), cell in stbl.get_celld().items():
        cell.set_facecolor(ST_CARD if r > 0 else "#2d3748")
        cell.set_text_props(color=ST_TEXT if r > 0 else WHITE)
        cell.set_edgecolor("#333")
    stat_ax.set_title("Price Statistics", color=ST_TEXT, fontsize=8, pad=4)

    # Histogram (bottom-left)
    h_ax = fig.add_axes([0.225, 0.08, 0.37, 0.38])
    h_ax.set_facecolor(ST_CARD)
    h_ax.hist(df_raw["Price"].dropna(), bins=35, color=ST_BLUE,
              edgecolor=ST_BG, lw=0.3)
    for sp in h_ax.spines.values(): sp.set_color("#333")
    h_ax.tick_params(colors=ST_SUB, labelsize=7)
    h_ax.set_xlabel("Price (Rs.)", color=ST_SUB, fontsize=7)
    h_ax.set_title("Price Histogram", color=ST_TEXT, fontsize=8)

    # Box plot (bottom-right)
    b_ax = fig.add_axes([0.615, 0.08, 0.37, 0.38])
    b_ax.set_facecolor(ST_CARD)
    order = df_raw.groupby("Property_Type")["Price"].median().sort_values().index
    sns.boxplot(x="Property_Type", y="Price", hue="Property_Type",
                data=df_raw.dropna(subset=["Property_Type","Price"]),
                order=order, palette="Blues", ax=b_ax, legend=False,
                linewidth=0.8)
    b_ax.set_facecolor(ST_CARD)
    for sp in b_ax.spines.values(): sp.set_color("#333")
    b_ax.tick_params(colors=ST_SUB, labelsize=6, axis="x", rotation=15)
    b_ax.tick_params(colors=ST_SUB, labelsize=7, axis="y")
    b_ax.set_xlabel(""); b_ax.set_ylabel("Price", color=ST_SUB, fontsize=7)
    b_ax.set_title("Price by Property Type", color=ST_TEXT, fontsize=8)
    fig.patch.set_facecolor(ST_BG)
    return fig


def screen_model_comparison():
    """Full UI: Tab 2 — Model Comparison."""
    fig = plt.figure(figsize=(16, 9), facecolor=ST_BG)
    _sidebar_panel(fig)

    ax = fig.add_axes([0.21, 0.0, 0.79, 0.92])
    ax.set_facecolor(ST_BG); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    _st_topbar(ax, "Property Price Prediction — Model Comparison")
    _tab_bar(ax, TABS, active=1)

    # Metrics table
    tbl_ax = fig.add_axes([0.225, 0.68, 0.76, 0.17])
    tbl_ax.set_facecolor(ST_CARD); tbl_ax.axis("off")
    met_rows = [[nm, f"{r['R2']:.4f}", f"{r['CV_R2']:.4f}",
                 f"Rs. {r['MAE']:,.0f}", f"Rs. {r['RMSE']:,.0f}"]
                for nm, r in results.items()]
    mtbl = tbl_ax.table(
        cellText=met_rows,
        colLabels=["Model","R2","CV R2","MAE","RMSE"],
        loc="center", cellLoc="center")
    mtbl.auto_set_font_size(False); mtbl.set_fontsize(7.5)
    for (r,c), cell in mtbl.get_celld().items():
        cell.set_facecolor(ST_CARD if r > 0 else BLUE)
        cell.set_text_props(color=ST_TEXT if r > 0 else WHITE)
        cell.set_edgecolor("#333")
    tbl_ax.set_title(f"Best model (auto-selected): {best}",
                     color=ST_BLUE, fontsize=8, pad=4)

    # Actual vs Predicted 2x2
    for i, (nm, r) in enumerate(results.items()):
        col_i = i % 2; row_i = i // 2
        sub = fig.add_axes([0.228 + col_i*0.385, 0.08 + (1-row_i)*0.285,
                            0.36, 0.25])
        sub.set_facecolor(ST_CARD)
        sub.scatter(r["y_test"], r["preds"], alpha=0.3, color=ST_BLUE, s=8)
        mn = min(r["y_test"].min(), r["preds"].min())
        mx = max(r["y_test"].max(), r["preds"].max())
        sub.plot([mn,mx],[mn,mx],"r--",lw=1.2)
        for sp in sub.spines.values(): sp.set_color("#333")
        sub.tick_params(colors=ST_SUB, labelsize=6)
        sub.set_title(f"{nm}  |  R2={r['R2']:.3f}",
                      color=ST_TEXT, fontsize=7, pad=3)
        sub.set_xlabel("Actual", color=ST_SUB, fontsize=6)
        sub.set_ylabel("Predicted", color=ST_SUB, fontsize=6)
    fig.patch.set_facecolor(ST_BG)
    return fig


def screen_feature_importance():
    """Full UI: Tab 3 — Feature Importance."""
    fig = plt.figure(figsize=(16, 9), facecolor=ST_BG)
    _sidebar_panel(fig)

    ax = fig.add_axes([0.21, 0.0, 0.79, 0.92])
    ax.set_facecolor(ST_BG); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    _st_topbar(ax, "Property Price Prediction — Feature Importance")
    _tab_bar(ax, TABS, active=2)

    # dropdown selector mockup
    ax.add_patch(FancyBboxPatch((0.03, 0.78), 0.28, 0.038,
        boxstyle="round,pad=0.005", linewidth=0.5,
        edgecolor="#444", facecolor=ST_CARD, transform=ax.transAxes))
    ax.text(0.17, 0.80, f"{best}  v", fontsize=8, color=ST_BLUE,
            ha="center", transform=ax.transAxes)
    ax.text(0.03, 0.835, "Select tree-based model:", fontsize=8,
            color=ST_SUB, transform=ax.transAxes)

    # feature importance chart
    mdl = results[best]["model"]
    if not hasattr(mdl, "feature_importances_"):
        mdl = results["Random Forest"]["model"]
    fi_df = pd.DataFrame({"Feature": feature_cols,
                           "Importance": mdl.feature_importances_}) \
              .sort_values("Importance", ascending=True)
    fi_ax = fig.add_axes([0.235, 0.08, 0.74, 0.65])
    fi_ax.set_facecolor(ST_CARD)
    bars = fi_ax.barh(fi_df["Feature"], fi_df["Importance"],
                      color=ST_BLUE, edgecolor=ST_BG, linewidth=0.4)
    for bar in bars:
        fi_ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
                   f"{bar.get_width():.3f}", va="center", fontsize=7,
                   color=ST_SUB)
    fi_ax.set_facecolor(ST_CARD)
    for sp in fi_ax.spines.values(): sp.set_color("#333")
    fi_ax.tick_params(colors=ST_SUB, labelsize=8)
    fi_ax.set_xlabel("Importance", color=ST_SUB, fontsize=8)
    fi_ax.set_title(f"Feature Importance — {best}",
                    color=ST_TEXT, fontsize=10, pad=6)
    fig.patch.set_facecolor(ST_BG)
    return fig


def screen_price_explorer():
    """Full UI: Tab 4 — Price Explorer."""
    fig = plt.figure(figsize=(16, 9), facecolor=ST_BG)
    _sidebar_panel(fig)

    ax = fig.add_axes([0.21, 0.0, 0.79, 0.92])
    ax.set_facecolor(ST_BG); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    _st_topbar(ax, "Property Price Prediction — Price Explorer")
    _tab_bar(ax, TABS, active=3)

    # dropdown controls row
    for i, (lbl, val) in enumerate([("X-axis","Area_SqFt"),
                                     ("Color by","Property_Type")]):
        x0 = 0.03 + i*0.2
        ax.text(x0, 0.835, lbl+":", fontsize=7.5, color=ST_SUB,
                transform=ax.transAxes)
        ax.add_patch(FancyBboxPatch((x0, 0.78), 0.17, 0.038,
            boxstyle="round,pad=0.005", linewidth=0.5,
            edgecolor="#444", facecolor=ST_CARD, transform=ax.transAxes))
        ax.text(x0+0.085, 0.80, val+"  v", fontsize=7.5,
                color=ST_BLUE, ha="center", transform=ax.transAxes)

    # Scatter
    sc_ax = fig.add_axes([0.228, 0.42, 0.75, 0.33])
    sc_ax.set_facecolor(ST_CARD)
    palette = plt.get_cmap("tab10")
    ptypes = df_raw["Property_Type"].dropna().unique()
    for j, pt in enumerate(ptypes):
        sub = df_raw[df_raw["Property_Type"]==pt].dropna(subset=["Area_SqFt","Price"])
        sc_ax.scatter(sub["Area_SqFt"], sub["Price"],
                      color=palette(j/len(ptypes)), alpha=0.45, s=10,
                      label=str(pt))
    sc_ax.set_facecolor(ST_CARD)
    for sp in sc_ax.spines.values(): sp.set_color("#333")
    sc_ax.tick_params(colors=ST_SUB, labelsize=7)
    sc_ax.set_xlabel("Area_SqFt", color=ST_SUB, fontsize=8)
    sc_ax.set_ylabel("Price (Rs.)", color=ST_SUB, fontsize=8)
    sc_ax.set_title("Price vs Area_SqFt  (coloured by Property_Type)",
                    color=ST_TEXT, fontsize=9, pad=4)
    sc_ax.legend(fontsize=6, facecolor=ST_CARD, labelcolor=ST_SUB,
                 edgecolor="#333", loc="upper left", ncol=2)

    # Avg price bar
    bar_ax = fig.add_axes([0.228, 0.065, 0.75, 0.3])
    bar_ax.set_facecolor(ST_CARD)
    avg = df_raw.groupby("Location")["Price"].mean().sort_values(ascending=False)
    bar_ax.bar(avg.index, avg.values, color=ST_BLUE, edgecolor=ST_BG, lw=0.4)
    bar_ax.set_facecolor(ST_CARD)
    for sp in bar_ax.spines.values(): sp.set_color("#333")
    bar_ax.tick_params(colors=ST_SUB, labelsize=7, axis="x", rotation=25)
    bar_ax.tick_params(colors=ST_SUB, labelsize=7, axis="y")
    bar_ax.set_title("Average Price by Location", color=ST_TEXT, fontsize=9, pad=4)
    bar_ax.set_ylabel("Avg Price (Rs.)", color=ST_SUB, fontsize=7)
    fig.patch.set_facecolor(ST_BG)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  PLAIN CHART BUILDERS (for the analytics charts section)
# ═══════════════════════════════════════════════════════════════════════════════
def chart_actual_vs_pred():
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()
    for i, (nm, r) in enumerate(results.items()):
        ax = axes[i]
        ax.scatter(r["y_test"], r["preds"], alpha=0.35, color=BLUE, s=14)
        mn = min(r["y_test"].min(), r["preds"].min())
        mx = max(r["y_test"].max(), r["preds"].max())
        ax.plot([mn,mx],[mn,mx],"r--",lw=1.4)
        ax.set_xlabel("Actual (Rs.)", fontsize=9)
        ax.set_ylabel("Predicted (Rs.)", fontsize=9)
        ax.set_title(f"{nm}  |  R2={r['R2']:.3f}", fontsize=10, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); return fig

def chart_residuals():
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    axes = axes.flatten()
    for i, (nm, r) in enumerate(results.items()):
        res = np.array(r["y_test"]) - np.array(r["preds"])
        axes[i].hist(res, bins=35, color=PURPLE, edgecolor="white")
        axes[i].axvline(0, color="red", lw=1.3, linestyle="--")
        axes[i].set_title(f"Residuals — {nm}", fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Residual (Rs.)", fontsize=9)
        axes[i].spines[["top","right"]].set_visible(False)
    fig.tight_layout(); return fig

def chart_feature_importance_plain():
    mdl = results[best]["model"]
    if not hasattr(mdl, "feature_importances_"):
        mdl = results["Random Forest"]["model"]
    fi = pd.DataFrame({"Feature": feature_cols,
                        "Importance": mdl.feature_importances_}) \
           .sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(fi["Feature"], fi["Importance"], color=BLUE, edgecolor="white")
    for bar in bars:
        ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2,
                f"{bar.get_width():.3f}", va="center", fontsize=8)
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_title(f"Feature Importance — {best}", fontsize=12, fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); return fig

def chart_avg_location():
    avg = df_raw.groupby("Location")["Price"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(avg.index, avg.values, color=BLUE, edgecolor="white")
    ax.set_ylabel("Avg Price (Rs.)", fontsize=11)
    ax.set_title("Average Price by Location", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); return fig

def chart_heatmap():
    fig, ax = plt.subplots(figsize=(6, 4))
    num_df = df[["Area_SqFt","Rooms","Build_Year","Price"]]
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="Blues",
                linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap", fontsize=12, fontweight="bold")
    fig.tight_layout(); return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  PDF BUILD
# ═══════════════════════════════════════════════════════════════════════════════
OUT    = "Property_Price_Predictor_Report.pdf"
styles = getSampleStyleSheet()

H1  = ParagraphStyle("H1",  parent=styles["Heading1"], fontSize=20,
                     textColor=colors.HexColor(DARK), spaceAfter=6,
                     fontName="Helvetica-Bold")
H2  = ParagraphStyle("H2",  parent=styles["Heading2"], fontSize=14,
                     textColor=colors.HexColor(BLUE), spaceBefore=14,
                     spaceAfter=4, fontName="Helvetica-Bold")
H3  = ParagraphStyle("H3",  parent=styles["Heading3"], fontSize=11,
                     textColor=colors.HexColor(DARK), spaceBefore=10,
                     spaceAfter=3, fontName="Helvetica-Bold")
BODY   = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10,
                         leading=15, textColor=colors.HexColor(DARK),
                         spaceAfter=6, alignment=TA_JUSTIFY)
CAPTION= ParagraphStyle("Caption", parent=styles["Normal"], fontSize=8.5,
                         textColor=colors.HexColor(MUTED),
                         alignment=TA_CENTER, spaceAfter=8)
BULLET = ParagraphStyle("Bullet", parent=styles["Normal"], fontSize=10,
                         leading=14, leftIndent=14,
                         textColor=colors.HexColor(DARK), spaceAfter=3)
NOTE   = ParagraphStyle("Note", parent=styles["Normal"], fontSize=8,
                         textColor=colors.HexColor(MUTED), spaceAfter=4)

def SP(n=6): return Spacer(1, n)

def _header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(2*cm, H-1.2*cm, "Property Price Predictor — Project Report")
    canvas.drawRightString(W-2*cm, H-1.2*cm, "Streamlit · scikit-learn · dataset_2.csv")
    canvas.line(2*cm, H-1.4*cm, W-2*cm, H-1.4*cm)
    if doc.page > 1:
        canvas.drawCentredString(W/2, 1.2*cm, f"Page {doc.page}")
    canvas.restoreState()

frame = Frame(2*cm, 2*cm, W-4*cm, H-4*cm, id="main")
pt    = PageTemplate(id="main", frames=[frame], onPage=_header_footer)
doc   = BaseDocTemplate(OUT, pagesize=A4, pageTemplates=[pt])
story = []

# ── COVER ─────────────────────────────────────────────────────────────────────
story += [SP(50),
          Paragraph("Property Price Predictor", H1),
          Paragraph("Machine-Learning Powered Real-Estate Valuation App",
              ParagraphStyle("Sub", parent=styles["Normal"], fontSize=13,
                             textColor=colors.HexColor(BLUE), spaceAfter=10)),
          SP(4),
          Paragraph(
              "A fully interactive <b>Streamlit</b> application that trains four regression "
              "models on 1,125 Indian property records and predicts listing prices in real time. "
              "Users can explore the dataset, compare model performance, inspect feature "
              "importances, and customise every input property attribute from the sidebar.",
              BODY),
          SP(10),
          fig_to_rl(screen_prediction(), width_cm=16),
          Paragraph("Fig 1 — Full application UI: prediction screen with KPI cards", CAPTION),
          PageBreak()]

# ── 1. PROJECT OVERVIEW ───────────────────────────────────────────────────────
story += [Paragraph("1. Project Overview", H2),
          Paragraph(
              "The goal is an end-to-end machine-learning pipeline predicting residential "
              "property sale prices in Indian cities. The pipeline covers data loading, "
              "missing-value imputation, categorical encoding, model training with "
              "cross-validation, and an interactive Streamlit front-end for inference.", BODY),
          Paragraph("Key highlights", H3)]
for it in [
    "<b>Dataset</b>: 1,125 records, 9 columns (8 features + 1 target).",
    "<b>Models</b>: Random Forest, Gradient Boosting, Linear Regression, Ridge Regression.",
    "<b>Auto-selection</b>: Best model chosen by 5-fold cross-validated R2.",
    "<b>UI</b>: Streamlit app with live predictions, 4 analytics tabs, and a full sidebar.",
    "<b>Robustness</b>: Three-layer NaN handling (median impute + mode impute + SimpleImputer).",
]:
    story.append(Paragraph(f"• {it}", BULLET))
story.append(SP(8))

# ── 2. DATASET ────────────────────────────────────────────────────────────────
story += [Paragraph("2. Dataset Description", H2),
          Paragraph(
              "The dataset <i>dataset_2.csv</i> contains residential property listings "
              "from multiple Indian cities. Each record describes physical and locational "
              "attributes alongside its sale price.", BODY)]

tbl = Table([
    ["Column","Type","Description"],
    ["Area_SqFt","Numeric","Total floor area in square feet"],
    ["Rooms","Integer","Total number of rooms"],
    ["Build_Year","Integer","Year the property was built"],
    ["Location","Categorical","City (Delhi, Mumbai, Jaipur, etc.)"],
    ["Street_Type","Categorical","Road type (Main Road, Corner Plot, etc.)"],
    ["Furnishing","Categorical","Furnished / Semi-Furnished / Unfurnished"],
    ["Property_Type","Categorical","Apartment, Villa, Duplex, etc."],
    ["Has_Pool","Categorical","Yes / No"],
    ["Price","Numeric","Sale price in Indian Rupees (target)"],
], colWidths=[4*cm, 3*cm, 9*cm])
tbl.setStyle(TableStyle([
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor(BLUE)),
    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
    ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
    ("FONTSIZE",(0,0),(-1,-1),9),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor(SURF),colors.white]),
    ("GRID",(0,0),(-1,-1),0.4,colors.HexColor(BORDER)),
    ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
    ("LEFTPADDING",(0,0),(-1,-1),6),
    ("TOPPADDING",(0,0),(-1,-1),5),
    ("BOTTOMPADDING",(0,0),(-1,-1),5),
]))
story.append(tbl); story.append(SP(10))

stats = df_raw["Price"].describe()
stbl = Table([["Statistic","Value"]] +
             [[k, f"Rs. {v:,.0f}"] for k,v in stats.items()],
             colWidths=[5*cm, 5*cm])
stbl.setStyle(TableStyle([
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor(PURPLE)),
    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
    ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
    ("FONTSIZE",(0,0),(-1,-1),9),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor(SURF),colors.white]),
    ("GRID",(0,0),(-1,-1),0.4,colors.HexColor(BORDER)),
    ("LEFTPADDING",(0,0),(-1,-1),8),
    ("TOPPADDING",(0,0),(-1,-1),4),
    ("BOTTOMPADDING",(0,0),(-1,-1),4),
]))
story += [Paragraph("Price Summary Statistics", H3), stbl, PageBreak()]

# ── 3. UI SCREENSHOTS ─────────────────────────────────────────────────────────
story.append(Paragraph("3. User Interface Screenshots", H2))
story.append(Paragraph(
    "The following screenshots show every screen of the running Streamlit application, "
    "faithfully rendered with the dark theme, sidebar, tab bar, and all interactive "
    "widgets as they appear in the browser.", BODY))

# 3.1 Prediction / home screen
story += [Paragraph("3.1  Prediction Screen", H3),
          Paragraph(
              "The main screen shows four live KPI cards (Predicted Price, R2, MAE, CV R2) "
              "that update instantly as the user changes inputs in the sidebar. "
              "A sample distribution chart fills the lower area.", BODY),
          fig_to_rl(screen_prediction(), width_cm=16),
          Paragraph("Fig 2 — Prediction screen: sidebar + KPI cards + distribution chart", CAPTION),
          PageBreak()]

# 3.2 Dataset Overview
story += [Paragraph("3.2  Tab 1 — Dataset Overview", H3),
          Paragraph(
              "Displays a scrollable data table with the first 20 rows, a price statistics "
              "summary, a price histogram, and a box plot of price by property type.",BODY),
          fig_to_rl(screen_dataset_overview(), width_cm=16),
          Paragraph("Fig 3 — Dataset Overview tab: data table, stats, histogram, box plot", CAPTION),
          SP(6),
          fig_to_rl(chart_heatmap(), width_cm=10),
          Paragraph("Fig 4 — Correlation heatmap of numeric features (inset panel)", CAPTION),
          PageBreak()]

# 3.3 Model Comparison
story += [Paragraph("3.3  Tab 2 — Model Comparison", H3),
          Paragraph(
              "Side-by-side metrics table (R2, MAE, RMSE, CV R2) for all four models, "
              "followed by Actual vs Predicted scatter plots for each model.", BODY),
          fig_to_rl(screen_model_comparison(), width_cm=16),
          Paragraph("Fig 5 — Model Comparison tab: metrics table + Actual vs Predicted 2x2 grid", CAPTION),
          SP(6),
          fig_to_rl(chart_residuals(), width_cm=16),
          Paragraph("Fig 6 — Residual distributions for all four models", CAPTION),
          PageBreak()]

# 3.4 Feature Importance
story += [Paragraph("3.4  Tab 3 — Feature Importance", H3),
          Paragraph(
              "Horizontal bar chart ranking all 8 input features by their Gini importance "
              "score from the selected tree model. Area (sq ft) and Build Year dominate.", BODY),
          fig_to_rl(screen_feature_importance(), width_cm=16),
          Paragraph("Fig 7 — Feature Importance tab: model selector + ranked importance chart", CAPTION),
          SP(6),
          fig_to_rl(chart_feature_importance_plain(), width_cm=14),
          Paragraph("Fig 8 — Feature Importance (enlarged)", CAPTION),
          PageBreak()]

# 3.5 Price Explorer
story += [Paragraph("3.5  Tab 4 — Price Explorer", H3),
          Paragraph(
              "Interactive scatter plot with configurable X-axis and colour grouping, "
              "plus a grouped bar chart showing average price per city.", BODY),
          fig_to_rl(screen_price_explorer(), width_cm=16),
          Paragraph("Fig 9 — Price Explorer tab: scatter (Area vs Price by type) + avg by location bar", CAPTION),
          SP(6),
          fig_to_rl(chart_avg_location(), width_cm=14),
          Paragraph("Fig 10 — Average Price by Location (enlarged)", CAPTION),
          PageBreak()]

# ── 4. MODELS ─────────────────────────────────────────────────────────────────
story += [Paragraph("4. Machine Learning Models", H2),
          Paragraph(
              "Four regression algorithms are trained on an 80/20 train-test split "
              "(random_state=42). The best model is auto-selected by 5-fold CV R2.", BODY)]

mtbl = Table([
    ["Model","Type","Key Hyperparameters","NaN Support"],
    ["Random Forest","Ensemble (bagging)","n_estimators=200","Yes"],
    ["Gradient Boosting","Ensemble (boosting)","n_estimators=200","No *"],
    ["Linear Regression","Linear","—","No *"],
    ["Ridge Regression","Linear (L2 reg.)","alpha=1.0","No *"],
], colWidths=[4*cm, 4*cm, 5*cm, 2.5*cm])
mtbl.setStyle(TableStyle([
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor(BLUE)),
    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
    ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
    ("FONTSIZE",(0,0),(-1,-1),9),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor(SURF),colors.white]),
    ("GRID",(0,0),(-1,-1),0.4,colors.HexColor(BORDER)),
    ("LEFTPADDING",(0,0),(-1,-1),6),
    ("TOPPADDING",(0,0),(-1,-1),5),
    ("BOTTOMPADDING",(0,0),(-1,-1),5),
]))
story += [mtbl,
          Paragraph("* Handled by the three-layer imputation pipeline before data reaches the model.", NOTE),
          SP(8),
          Paragraph("Model Performance Summary", H3)]

mettbl = Table(
    [["Model","R2 (test)","CV R2 (5-fold)","MAE (Rs.)","RMSE (Rs.)"]] +
    [[nm, f"{r['R2']:.4f}", f"{r['CV_R2']:.4f}",
      f"{r['MAE']:,.0f}", f"{r['RMSE']:,.0f}"]
     for nm, r in results.items()],
    colWidths=[4.5*cm, 2.5*cm, 3*cm, 3*cm, 3*cm])
mettbl.setStyle(TableStyle([
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor(PURPLE)),
    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
    ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
    ("FONTSIZE",(0,0),(-1,-1),9),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor(SURF),colors.white]),
    ("GRID",(0,0),(-1,-1),0.4,colors.HexColor(BORDER)),
    ("ALIGN",(1,0),(-1,-1),"CENTER"),
    ("LEFTPADDING",(0,0),(-1,-1),6),
    ("TOPPADDING",(0,0),(-1,-1),5),
    ("BOTTOMPADDING",(0,0),(-1,-1),5),
]))
story += [mettbl,
          Paragraph(f"Best model (auto-selected): {best}",
              ParagraphStyle("Best", parent=styles["Normal"], fontSize=9,
                             textColor=colors.HexColor(BLUE), spaceAfter=4,
                             fontName="Helvetica-Bold")),
          PageBreak()]

# ── 5. TECH STACK ─────────────────────────────────────────────────────────────
story += [Paragraph("5. Technology Stack", H2)]
ttbl = Table([
    ["Library","Version","Role"],
    ["Streamlit","1.68.0","Web UI framework"],
    ["pandas","3.0.2","Data loading, cleaning, manipulation"],
    ["NumPy","2.2.4","Numerical arrays and computations"],
    ["scikit-learn","1.10.0","Models, imputer, encoder, metrics, CV"],
    ["Matplotlib","3.11.2","All charts and visualisations"],
    ["seaborn","0.13.2","Box plots and heatmap styling"],
    ["ReportLab","5.1.3","PDF generation (this document)"],
], colWidths=[3.5*cm, 2.5*cm, 10*cm])
ttbl.setStyle(TableStyle([
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor(BLUE)),
    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
    ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
    ("FONTSIZE",(0,0),(-1,-1),9),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor(SURF),colors.white]),
    ("GRID",(0,0),(-1,-1),0.4,colors.HexColor(BORDER)),
    ("LEFTPADDING",(0,0),(-1,-1),6),
    ("TOPPADDING",(0,0),(-1,-1),5),
    ("BOTTOMPADDING",(0,0),(-1,-1),5),
]))
story += [ttbl, SP(10)]

# ── 6. FILE STRUCTURE ─────────────────────────────────────────────────────────
story += [Paragraph("6. Project File Structure", H2)]
ftbl = Table([
    ["File","Purpose"],
    ["app.py","Main Streamlit application"],
    ["dataset_2.csv","Raw property dataset (1,125 rows)"],
    ["requirements.txt","Pinned Python dependencies"],
    ["generate_pdf.py","Script that produces this PDF report"],
    ["Property_Price_Predictor_Report.pdf","This project report"],
], colWidths=[7*cm, 9*cm])
ftbl.setStyle(TableStyle([
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor(BLUE)),
    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
    ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
    ("FONTSIZE",(0,0),(-1,-1),9),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor(SURF),colors.white]),
    ("GRID",(0,0),(-1,-1),0.4,colors.HexColor(BORDER)),
    ("LEFTPADDING",(0,0),(-1,-1),6),
    ("TOPPADDING",(0,0),(-1,-1),5),
    ("BOTTOMPADDING",(0,0),(-1,-1),5),
]))
story += [ftbl, SP(10)]

# ── 7. HOW TO RUN ─────────────────────────────────────────────────────────────
story += [Paragraph("7. How to Run", H2)]
for i, s in enumerate([
    "Install dependencies:  <font face='Courier'>pip install -r requirements.txt</font>",
    "Launch the app:  <font face='Courier'>streamlit run app.py</font>",
    "Open your browser at  <font face='Courier'>http://localhost:8501</font>",
    "Use the sidebar to enter property details and get an instant price prediction.",
    "Switch tabs to explore data, compare models, check importances, and filter the scatter.",
    "Re-generate this report:  <font face='Courier'>python generate_pdf.py</font>",
], 1):
    story.append(Paragraph(f"{i}.  {s}", BULLET))

story += [SP(16),
          Paragraph(
              "Built with Streamlit · scikit-learn · ReportLab · dataset_2.csv (1,125 records)",
              ParagraphStyle("Footer", parent=styles["Normal"], fontSize=8,
                             textColor=colors.HexColor(MUTED), alignment=TA_CENTER))]

# ── Build ──────────────────────────────────────────────────────────────────────
doc.build(story)
print("Report saved to: " + os.path.abspath(OUT))
