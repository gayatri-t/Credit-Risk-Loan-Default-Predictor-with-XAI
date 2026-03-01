import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Credit Risk Scoring", layout="wide")

MODEL_PATH = "xgb_underwriting_pipeline.joblib"
SAMPLE_DATA_PATH = "val_sample.csv"  # optional but recommended

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_sample_data():
    return pd.read_csv(SAMPLE_DATA_PATH, low_memory=False)

def bucketize(p, t1=0.15, t2=0.30):
    if p < t1:
        return "APPROVE"
    elif p < t2:
        return "REVIEW"
    return "REJECT"

st.title("Credit Risk Scoring Dashboard")
st.caption("XGBoost + preprocessing pipeline • Risk buckets • SHAP explainability")

# --- Load model ---
try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model from {MODEL_PATH}. Error: {e}")
    st.stop()

# Sidebar controls
st.sidebar.header("Risk Policy")
t1 = st.sidebar.slider("Approve threshold (t1)", 0.01, 0.50, 0.15, 0.01)
t2 = st.sidebar.slider("Reject threshold (t2)", 0.05, 0.90, 0.30, 0.01)
if t2 <= t1:
    st.sidebar.warning("Reject threshold (t2) must be > approve threshold (t1).")

tabs = st.tabs(["Portfolio (Sample)", "Applicant Scoring", "Explainability"])

# =========================
# Tab 1: Portfolio (Sample)
# =========================
with tabs[0]:
    st.subheader("Portfolio View (uses val_sample.csv)")

    try:
        df = load_sample_data()
    except Exception as e:
        st.info(
            "No sample file found. Create val_sample.csv from your notebook and place it next to app.py.\n\n"
            f"Expected path: {SAMPLE_DATA_PATH}\nError: {e}"
        )
        df = None

    if df is not None:
        probs = model.predict_proba(df)[:, 1]
        scores = pd.DataFrame({"p_default": probs})
        scores["decision"] = scores["p_default"].apply(lambda p: bucketize(p, t1, t2))

        colA, colB = st.columns([1, 2])
        with colA:
            st.write("Decision counts")
            st.dataframe(scores["decision"].value_counts().rename("count"))

        with colB:
            st.write("Risk distribution")
            fig = plt.figure()
            plt.hist(scores["p_default"], bins=40)
            plt.xlabel("Predicted probability of default")
            plt.ylabel("Count")
            st.pyplot(fig)

# =========================
# Tab 2: Applicant Scoring
# =========================
with tabs[1]:
    st.subheader("Applicant Scoring")

    mode = st.radio("Select input mode", ["Pick from sample (recommended)", "Manual input (minimal)"], horizontal=True)

    if mode == "Pick from sample (recommended)":
        try:
            df = load_sample_data()
        except Exception as e:
            st.info(f"Place {SAMPLE_DATA_PATH} next to app.py. Error: {e}")
            st.stop()

        idx = st.number_input("Row index", min_value=0, max_value=len(df)-1, value=0, step=1)
        row = df.iloc[[int(idx)]]
        p = float(model.predict_proba(row)[:, 1][0])
        decision = bucketize(p, t1, t2)

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted default risk", f"{p:.3f}")
        c2.metric("Decision", decision)
        c3.metric("Policy", f"APPROVE < {t1:.2f}, REVIEW < {t2:.2f}, else REJECT")

        st.write("Applicant features")
        st.dataframe(row)

    else:
        st.subheader("Manual input (edit a real applicant row)")
    
        try:
            df = load_sample_data()
        except Exception as e:
            st.info(f"Place {SAMPLE_DATA_PATH} next to app.py. Error: {e}")
            st.stop()
    
        idx = st.number_input("Start from sample row index", min_value=0, max_value=len(df)-1, value=0, step=1)
        row = df.iloc[[int(idx)]].copy()
    
        st.caption("Edit a few fields below. All other required features are taken from the selected row.")
    
        # Only expose a few high-signal fields
        if "loan_amnt" in row.columns:
            row.at[row.index[0], "loan_amnt"] = st.number_input("loan_amnt", value=float(row["loan_amnt"].iloc[0]))
        if "int_rate" in row.columns:
            row.at[row.index[0], "int_rate"] = st.number_input("int_rate", value=float(row["int_rate"].iloc[0]))
        if "dti" in row.columns:
            row.at[row.index[0], "dti"] = st.number_input("dti", value=float(row["dti"].iloc[0]))
        if "annual_inc" in row.columns:
            row.at[row.index[0], "annual_inc"] = st.number_input("annual_inc", value=float(row["annual_inc"].iloc[0]))
        if "term" in row.columns:
            row.at[row.index[0], "term"] = st.selectbox("term", [" 36 months", " 60 months"],
                                                        index=0 if row["term"].iloc[0] == " 36 months" else 1)
    
        # Score
        p = float(model.predict_proba(row)[:, 1][0])
        decision = bucketize(p, t1, t2)
    
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted default risk", f"{p:.3f}")
        c2.metric("Decision", decision)
        c3.metric("Policy", f"APPROVE < {t1:.2f}, REVIEW < {t2:.2f}, else REJECT")
    
        with st.expander("Show full applicant record (all features)"):
            st.dataframe(row)

# =========================
# Tab 3: Explainability (SHAP)
# =========================
with tabs[2]:
    st.subheader("Explainability (SHAP)")

    try:
        df = load_sample_data()
    except Exception as e:
        st.info(f"Place {SAMPLE_DATA_PATH} next to app.py to run SHAP. Error: {e}")
        st.stop()

    n = st.slider("SHAP sample size (keep small)", 200, 1500, 400, 50)
    sample = df.sample(n, random_state=42)

    pre = model.named_steps["preprocessor"]
    clf = model.named_steps["classifier"]
    X_trans = pre.transform(sample)

    st.caption("Computing SHAP on a small sample. If it's slow, reduce the sample size.")

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_trans)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    topk = 20
    top_idx = np.argsort(mean_abs)[::-1][:topk]
    
    # Get real transformed feature names from the preprocessor
    try:
        feature_names = pre.get_feature_names_out()
    except Exception:
        # fallback if sklearn version is older
        feature_names = np.array([f"feature_{i}" for i in range(X_trans.shape[1])])
    
    top_labels = [feature_names[i] for i in top_idx]
    
    fig = plt.figure(figsize=(10, 6))
    plt.barh(range(topk)[::-1], mean_abs[top_idx][::-1])
    plt.yticks(range(topk)[::-1], top_labels[::-1])
    plt.xlabel("Mean |SHAP|")
    plt.title("Top SHAP drivers (named features)")
    st.pyplot(fig)