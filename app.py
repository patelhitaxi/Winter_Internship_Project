import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 Property Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load & cache data ─────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("dataset_2.csv")
    return df

@st.cache_data
def preprocess(df):
    df = df.copy()

    # ── Impute numeric columns with median ──────────────────────────────────
    num_cols = ["Area_SqFt", "Rooms", "Build_Year", "Price"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    # ── Impute categorical columns with mode ────────────────────────────────
    cat_cols = ["Location", "Street_Type", "Furnishing", "Property_Type", "Has_Pool"]
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # ── Encode categoricals ─────────────────────────────────────────────────
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders

@st.cache_resource
def train_models(df):
    feature_cols = [
        "Area_SqFt", "Rooms", "Build_Year",
        "Location_enc", "Street_Type_enc",
        "Furnishing_enc", "Property_Type_enc", "Has_Pool_enc",
    ]
    X = df[feature_cols].copy()
    y = df["Price"].copy()

    # Drop any rows where target is still NaN
    valid_mask = y.notna()
    X, y = X[valid_mask], y[valid_mask]

    # Final safety impute for feature NaNs (numeric median)
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        cv_r2 = cross_val_score(model, X, y, cv=5, scoring="r2").mean()
        results[name] = {
            "model": model,
            "preds": preds,
            "y_test": y_test,
            "MAE": mean_absolute_error(y_test, preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
            "R2": r2_score(y_test, preds),
            "CV_R2": cv_r2,
        }
    return results, X_train, X_test, y_train, y_test, feature_cols

# ── Main ──────────────────────────────────────────────────────────────────────
df_raw = load_data()
df, encoders = preprocess(df_raw)
results, X_train, X_test, y_train, y_test, feature_cols = train_models(df)

# pick best model by CV R²
best_name = max(results, key=lambda k: results[k]["CV_R2"])
best_model = results[best_name]["model"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("🔧 Input Features")
st.sidebar.caption("Fill in the property details to get a price estimate.")

area     = st.sidebar.number_input("Area (sq ft)", min_value=500, max_value=10000, value=2000, step=50)
rooms    = st.sidebar.slider("Number of Rooms", min_value=1, max_value=10, value=3)
year     = st.sidebar.number_input("Build Year", min_value=1950, max_value=2026, value=2010, step=1)
def _opts(col):
    return sorted(df_raw[col].dropna().astype(str).unique())

location = st.sidebar.selectbox("Location", _opts("Location"))
street   = st.sidebar.selectbox("Street Type", _opts("Street_Type"))
furnish  = st.sidebar.selectbox("Furnishing", _opts("Furnishing"))
prop_type= st.sidebar.selectbox("Property Type", _opts("Property_Type"))
has_pool = st.sidebar.radio("Has Pool?", ["Yes", "No"])

st.sidebar.divider()
st.sidebar.subheader("🤖 Model Selection")
model_choice = st.sidebar.selectbox(
    "Choose Model",
    list(results.keys()),
    index=list(results.keys()).index(best_name),
    help="Best model (by cross-validated R²) is pre-selected.",
)
selected_model = results[model_choice]["model"]

# ── Prediction ────────────────────────────────────────────────────────────────
def encode(col, val):
    le = encoders[col]
    if val in le.classes_:
        return le.transform([val])[0]
    return 0  # fallback for unseen labels

input_vec = np.array([[
    area, rooms, year,
    encode("Location", location),
    encode("Street_Type", street),
    encode("Furnishing", furnish),
    encode("Property_Type", prop_type),
    encode("Has_Pool", has_pool),
]])
predicted_price = selected_model.predict(input_vec)[0]

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🏠 Property Price Prediction")
st.markdown("Predict real-estate prices using machine learning on **1 125 property records**.")
st.divider()

# ── KPI row ───────────────────────────────────────────────────────────────────
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("💰 Predicted Price", f"₹ {predicted_price:,.0f}")
kpi2.metric("R² Score (test)", f"{results[model_choice]['R2']:.3f}")
kpi3.metric("MAE", f"₹ {results[model_choice]['MAE']:,.0f}")
kpi4.metric("CV R² (5-fold)", f"{results[model_choice]['CV_R2']:.3f}")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Dataset Overview", "📈 Model Comparison", "🔍 Feature Importance", "🗺️ Price Explorer"]
)

# ═══════════════════════════════ TAB 1 ═══════════════════════════════════════
with tab1:
    st.subheader("Dataset Overview")
    col_a, col_b = st.columns([2, 1])

    with col_a:
        st.dataframe(df_raw.head(20), use_container_width=True)

    with col_b:
        st.markdown("**Shape**")
        st.write(f"{df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
        st.markdown("**Price Statistics**")
        st.dataframe(
            df_raw["Price"].describe().rename("Value").apply(lambda x: f"₹ {x:,.0f}"),
            use_container_width=True,
        )

    st.markdown("### Price Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df_raw["Price"], bins=40, color="#3b82d4", edgecolor="white")
    axes[0].set_xlabel("Price (₹)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Price Histogram")

    sns.boxplot(x="Property_Type", y="Price", data=df_raw, ax=axes[1], palette="Blues")
    axes[1].set_title("Price by Property Type")
    axes[1].tick_params(axis="x", rotation=20)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Correlation Heatmap")
    num_df = df[["Area_SqFt", "Rooms", "Build_Year", "Price"]].copy()
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="Blues", ax=ax2)
    st.pyplot(fig2)
    plt.close(fig2)

# ═══════════════════════════════ TAB 2 ═══════════════════════════════════════
with tab2:
    st.subheader("Model Comparison")

    summary_rows = []
    for name, r in results.items():
        summary_rows.append({
            "Model": name,
            "R² (test)": round(r["R2"], 4),
            "CV R² (5-fold)": round(r["CV_R2"], 4),
            "MAE (₹)": f"{r['MAE']:,.0f}",
            "RMSE (₹)": f"{r['RMSE']:,.0f}",
        })
    summary_df = pd.DataFrame(summary_rows).set_index("Model")
    st.dataframe(summary_df, use_container_width=True)

    st.markdown(f"✅ **Best model (auto-selected):** {best_name}")

    st.markdown("### Actual vs Predicted — All Models")
    fig3, axes3 = plt.subplots(2, 2, figsize=(14, 10))
    axes3 = axes3.flatten()
    for idx, (name, r) in enumerate(results.items()):
        ax = axes3[idx]
        ax.scatter(r["y_test"], r["preds"], alpha=0.4, color="#3b82d4", s=20)
        mn = min(r["y_test"].min(), r["preds"].min())
        mx = max(r["y_test"].max(), r["preds"].max())
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5)
        ax.set_xlabel("Actual Price (₹)")
        ax.set_ylabel("Predicted Price (₹)")
        ax.set_title(f"{name}  |  R²={r['R2']:.3f}")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    st.markdown("### Residual Distribution")
    fig4, axes4 = plt.subplots(2, 2, figsize=(14, 8))
    axes4 = axes4.flatten()
    for idx, (name, r) in enumerate(results.items()):
        residuals = np.array(r["y_test"]) - np.array(r["preds"])
        axes4[idx].hist(residuals, bins=35, color="#7c5cd8", edgecolor="white")
        axes4[idx].axvline(0, color="red", linestyle="--")
        axes4[idx].set_title(f"Residuals — {name}")
        axes4[idx].set_xlabel("Residual (₹)")
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close(fig4)

# ═══════════════════════════════ TAB 3 ═══════════════════════════════════════
with tab3:
    st.subheader("Feature Importance")
    tree_models = {k: v for k, v in results.items() if hasattr(v["model"], "feature_importances_")}

    if tree_models:
        fi_choice = st.selectbox("Select tree-based model", list(tree_models.keys()))
        importances = tree_models[fi_choice]["model"].feature_importances_
        fi_df = (
            pd.DataFrame({"Feature": feature_cols, "Importance": importances})
            .sort_values("Importance", ascending=True)
        )
        fig5, ax5 = plt.subplots(figsize=(8, 5))
        ax5.barh(fi_df["Feature"], fi_df["Importance"], color="#3b82d4")
        ax5.set_xlabel("Importance")
        ax5.set_title(f"Feature Importance — {fi_choice}")
        st.pyplot(fig5)
        plt.close(fig5)
    else:
        st.info("Feature importance is only available for tree-based models.")

# ═══════════════════════════════ TAB 4 ═══════════════════════════════════════
with tab4:
    st.subheader("Price Explorer")
    col_x, col_y, col_hue = st.columns(3)
    x_axis   = col_x.selectbox("X-axis", ["Area_SqFt", "Rooms", "Build_Year"], index=0)
    hue_axis = col_hue.selectbox("Color by", ["Location", "Property_Type", "Furnishing", "Has_Pool"], index=1)

    fig6, ax6 = plt.subplots(figsize=(10, 5))
    for grp, sub in df_raw.groupby(hue_axis):
        ax6.scatter(sub[x_axis], sub["Price"], label=str(grp), alpha=0.5, s=20)
    ax6.set_xlabel(x_axis)
    ax6.set_ylabel("Price (₹)")
    ax6.set_title(f"Price vs {x_axis} (coloured by {hue_axis})")
    ax6.legend(loc="upper left", fontsize=7, ncol=2)
    st.pyplot(fig6)
    plt.close(fig6)

    st.markdown("### Average Price by Category")
    cat_col = st.selectbox("Group by", ["Location", "Property_Type", "Furnishing", "Street_Type", "Has_Pool"])
    avg_price = df_raw.groupby(cat_col)["Price"].mean().sort_values(ascending=False)
    fig7, ax7 = plt.subplots(figsize=(10, 4))
    ax7.bar(avg_price.index, avg_price.values, color="#3b82d4", edgecolor="white")
    ax7.set_ylabel("Avg Price (₹)")
    ax7.set_title(f"Average Price by {cat_col}")
    ax7.tick_params(axis="x", rotation=30)
    st.pyplot(fig7)
    plt.close(fig7)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with Streamlit · scikit-learn · dataset_2.csv (1 125 records)")
