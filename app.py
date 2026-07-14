"""
Customer Churn Predictor — Kaggle Playground Series 2026
Interactive showcase of a LightGBM model that predicts the probability a
telecom customer churns. Validation ROC-AUC computed by 5-fold CV.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial import cKDTree

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load("model/churn_lgbm.joblib")
    meta = joblib.load("model/churn_meta.joblib")
    meta["_tree"] = cKDTree(meta["orig_std"])   # rebuild KD-tree once
    return model, meta


model, meta = load_artifacts()
FEATURES = meta["features"]
CATEGORICAL = meta["categorical"]
CAT_OPTIONS = meta["cat_options"]
RANGES = meta["num_ranges"]  # {col: (low, median, high)}
FE_COLS = meta["fe_cols"]
COLS3 = meta["cols3"]
MU, SD = meta["mu"], meta["sd"]
MC_FREQ = meta["mc_freq"]


def _snap(vals, ov):
    idx = np.clip(np.searchsorted(ov, vals), 1, len(ov) - 1)
    left, right = ov[idx - 1], ov[idx]
    return np.where(np.abs(vals - left) <= np.abs(vals - right), left, right)


def _digits(f, s, col):
    x = s.values if hasattr(s, "values") else np.asarray(s)
    fr = x - np.floor(x)
    f[f"{col}_d1"] = np.floor(fr * 10)
    f[f"{col}_d2"] = np.floor(fr * 100) % 10
    f[f"{col}_frac100"] = np.round(fr * 100)
    f[f"{col}_mod10"] = np.floor(x) % 10
    f[f"{col}_isround"] = (fr < 0.005).astype(int)


def engineer(df):
    """Rebuild the section-10 engineered features for a batch of rows."""
    f = df[FEATURES].copy()
    for c in CATEGORICAL:
        f[c] = pd.Categorical(f[c], categories=CAT_OPTIONS[c])
    f["TC_deviation"] = df["TotalCharges"] - df["tenure"] * df["MonthlyCharges"]
    f["TC_per_month"] = df["TotalCharges"] / (df["tenure"] + 1)
    f["MC_snap"] = _snap(df["MonthlyCharges"].values, meta["mc_sorted"])
    f["MC_snap_diff"] = df["MonthlyCharges"].values - f["MC_snap"]
    f["TC_snap"] = _snap(df["TotalCharges"].values, meta["tc_sorted"])
    f["TC_snap_diff"] = df["TotalCharges"].values - f["TC_snap"]
    _, nn = meta["_tree"].query(((df[COLS3].values - MU) / SD), k=1)
    f["orig_nn_churn"] = meta["orig_y"][nn]
    f["mc_snap_freq"] = (pd.Series(np.round(f["MC_snap"], 2))
                         .map(MC_FREQ).fillna(0).values)
    _digits(f, df["MonthlyCharges"], "MC")
    _digits(f, df["TotalCharges"], "TC")
    return f[FE_COLS]


def predict_batch(df):
    return model.predict_proba(engineer(df))[:, 1]


def predict(inputs):
    return float(predict_batch(pd.DataFrame([inputs]))[0])


def opt(col, default=None):
    """Selectbox for a categorical column, defaulting sensibly."""
    choices = CAT_OPTIONS[col]
    idx = choices.index(default) if default in choices else 0
    return st.selectbox(col, choices, index=idx)


# ---------------------------------------------------------------------------
st.title("📉 Customer Churn Predictor")
st.caption("Kaggle Playground Series 2026 · tuned LightGBM + feature engineering · "
           "5-fold CV ROC-AUC ≈ **0.917**")

st.markdown(
    "Will this customer **churn** (leave)? Set their profile below and the model "
    "returns a probability. Trained on 594,194 customers."
)

tab_predict, tab_model = st.tabs(["🔮 Predict", "📊 How the model was built"])

# ===========================================================================
with tab_predict:
    st.markdown("#### Key drivers")
    col1, col2 = st.columns(2)
    with col1:
        contract = opt("Contract", "Month-to-month")
        internet = opt("InternetService", "Fiber optic")
    with col2:
        tenure = st.slider("Tenure (months with the company)", 1, 72,
                           int(RANGES["tenure"][1]))
        monthly = st.slider("Monthly charges ($)",
                            float(round(RANGES["MonthlyCharges"][0])),
                            float(round(RANGES["MonthlyCharges"][2])),
                            float(round(RANGES["MonthlyCharges"][1], 1)))

    total = st.slider("Total charges to date ($)", 0.0,
                      float(round(RANGES["TotalCharges"][2])),
                      float(round(min(monthly * tenure, RANGES["TotalCharges"][2]))),
                      help="Roughly monthly charges × tenure")

    with st.expander("Full customer profile (sensible defaults otherwise)"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = opt("gender")
            senior = 1 if st.checkbox("Senior citizen") else 0
            partner = opt("Partner")
            dependents = opt("Dependents")
            phone = opt("PhoneService", "Yes")
        with c2:
            multiline = opt("MultipleLines")
            security = opt("OnlineSecurity")
            backup = opt("OnlineBackup")
            protection = opt("DeviceProtection")
            support = opt("TechSupport")
        with c3:
            tv = opt("StreamingTV")
            movies = opt("StreamingMovies")
            paperless = opt("PaperlessBilling", "Yes")
            payment = opt("PaymentMethod")

    inputs = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiline, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }

    prob = predict(inputs)
    st.metric("Churn probability", f"{prob:.1%}")
    st.progress(prob)
    if prob >= 0.5:
        st.error("⚠️ High churn risk — worth a retention offer.")
    else:
        st.success("✅ Low churn risk.")

    # Showcase: sweep tenure and watch churn risk fall
    st.markdown("#### How churn risk changes with tenure")
    sweep = pd.DataFrame([{**inputs, "tenure": t,
                          "TotalCharges": min(monthly * t, RANGES["TotalCharges"][2])}
                         for t in range(1, 73)])
    curve = pd.Series(predict_batch(sweep),
                      index=range(1, 73), name="P(churn)")
    curve.index.name = "Tenure (months)"
    st.line_chart(curve)
    st.caption("Everything else held at your settings — only tenure varies. "
               "Loyalty lowers churn risk, exactly as a retention team expects.")

# ===========================================================================
with tab_model:
    st.markdown("""
### The problem

Predict the probability that a telecom customer churns. It's a binary
classification task scored by **ROC-AUC**, so the model outputs a probability
rather than a yes/no.

### Why LightGBM (and not deep learning)?

The data is **tabular** — 594k customers described by mixed categorical and
numeric columns. On tabular data gradient boosting almost always beats neural
networks while training in seconds.

### What drives churn?
""")
    contract_rates = pd.Series(meta["churn_by_contract"], name="Churn rate")
    st.bar_chart(contract_rates)
    st.caption("Month-to-month customers churn far more than those on longer "
               "contracts — the single strongest retention lever in the data.")

    st.markdown("### What the model pays attention to")
    imp = pd.Series(meta["importance"]).sort_values().tail(10)
    st.bar_chart(imp)
    st.caption("LightGBM feature importance. Charges, tenure and contract type "
               "lead — matching the business intuition.")

    st.markdown(
        "---\n"
        "Built as a showcase for the **Kaggle Playground Series 2026** customer "
        "churn competition. The full notebook covers EDA, honest 5-fold "
        "cross-validation, baselines and a LightGBM + HistGB ensemble.")
