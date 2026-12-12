"""Streamlit web app: predict whether a telecom customer will churn.

The model (churn_model.joblib) is produced by the last section of the notebook.
The form below asks for the original Telco columns, then applies exactly the same
encoding and feature engineering as the notebook before calling the model.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")
st.markdown(f"<style>{(Path(__file__).parent / 'styles.css').read_text()}</style>",
            unsafe_allow_html=True)

MODEL_PATH = Path(__file__).parent / "churn_model.joblib"
SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


def yes_no(value):
    return 1 if value == "Yes" else 0


def build_features(inp: dict, columns: list) -> pd.DataFrame:
    """Same encoding + feature engineering as the notebook (sections 4 and 6)."""
    has_internet = inp["InternetService"] != "No"
    has_phone = inp["PhoneService"] == "Yes"

    row = {
        "gender": 1 if inp["gender"] == "Male" else 0,
        "SeniorCitizen": yes_no(inp["SeniorCitizen"]),
        "Partner": yes_no(inp["Partner"]),
        "Dependents": yes_no(inp["Dependents"]),
        "tenure": inp["tenure"],
        "PhoneService": yes_no(inp["PhoneService"]),
        # 'No phone service' / 'No internet service' were merged into 'No' in the notebook
        "MultipleLines": yes_no(inp["MultipleLines"]) if has_phone else 0,
        "PaperlessBilling": yes_no(inp["PaperlessBilling"]),
        "MonthlyCharges": inp["MonthlyCharges"],
        "TotalCharges": inp["TotalCharges"],
    }
    for s in SERVICES:
        row[s] = yes_no(inp[s]) if has_internet else 0

    # One-hot encoding (drop_first=True): base categories are
    # Month-to-month, DSL and Bank transfer (automatic)
    row["Contract_One year"] = int(inp["Contract"] == "One year")
    row["Contract_Two year"] = int(inp["Contract"] == "Two year")
    row["InternetService_Fiber optic"] = int(inp["InternetService"] == "Fiber optic")
    row["InternetService_No"] = int(inp["InternetService"] == "No")
    row["PaymentMethod_Credit card (automatic)"] = int(inp["PaymentMethod"] == "Credit card (automatic)")
    row["PaymentMethod_Electronic check"] = int(inp["PaymentMethod"] == "Electronic check")
    row["PaymentMethod_Mailed check"] = int(inp["PaymentMethod"] == "Mailed check")

    # Engineered features
    row["num_services"] = sum(row[s] for s in SERVICES)
    t = inp["tenure"]
    row["tenure_group_13-24"] = int(13 <= t <= 24)
    row["tenure_group_25-48"] = int(25 <= t <= 48)
    row["tenure_group_49-72"] = int(t >= 49)
    row["is_monthly"] = int(inp["Contract"] == "Month-to-month")
    row["has_support"] = int(row["TechSupport"] == 1 or row["OnlineSecurity"] == 1)
    row["auto_pay"] = 1 - (row["PaymentMethod_Electronic check"] + row["PaymentMethod_Mailed check"])
    row["has_family"] = int(row["Partner"] == 1 or row["Dependents"] == 1)

    missing = [c for c in columns if c not in row]
    if missing:
        raise KeyError(f"The app does not build these model columns: {missing}")
    return pd.DataFrame([row])[columns]          # same columns, same order as in training


# ------------------------------------------------------------------ page
st.title("📉 Customer Churn Predictor")
st.write("Enter the customer's information and get the probability that the customer will leave the service.")

if not MODEL_PATH.exists():
    st.error("`churn_model.joblib` was not found. Run the last section of the notebook "
             "and put the generated file in the same folder as `app.py`.")
    st.stop()

bundle = load_bundle()
model, columns = bundle["model"], bundle["columns"]
threshold = float(bundle.get("threshold", 0.5))

with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {bundle.get('model_name', 'unknown')}")
    if "test_auc" in bundle:
        st.write(f"**Test AUC:** {bundle['test_auc']:.3f}")
    st.write(f"**Decision threshold:** {threshold:.2f}")
    st.caption("A customer is flagged as 'likely to churn' when the probability is at least "
               "this threshold. It was chosen on the training data to catch more churners.")

st.subheader("Customer profile")
c1, c2 = st.columns(2)
with c1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Has a partner", ["No", "Yes"])
    dependents = st.selectbox("Has dependents", ["No", "Yes"])
with c2:
    tenure = st.slider("Tenure (months with the company)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])

st.subheader("Services")
c3, c4 = st.columns(2)
with c3:
    phone = st.selectbox("Phone service", ["Yes", "No"])
    multiple = st.selectbox("Multiple lines", ["No", "Yes"], disabled=(phone == "No"))
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
with c4:
    no_net = internet == "No"
    online_sec = st.selectbox("Online security", ["No", "Yes"], disabled=no_net)
    online_bak = st.selectbox("Online backup", ["No", "Yes"], disabled=no_net)
    device = st.selectbox("Device protection", ["No", "Yes"], disabled=no_net)
    tech = st.selectbox("Tech support", ["No", "Yes"], disabled=no_net)
    stream_tv = st.selectbox("Streaming TV", ["No", "Yes"], disabled=no_net)
    stream_mv = st.selectbox("Streaming movies", ["No", "Yes"], disabled=no_net)

st.subheader("Charges")
monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
manual_total = st.checkbox("I know the total charges")
if manual_total:
    total = st.number_input("Total charges ($)", min_value=0.0, max_value=15000.0,
                            value=float(round(tenure * monthly, 2)), step=10.0)
else:
    total = round(tenure * monthly, 2)
    st.caption(f"Total charges are estimated as tenure × monthly charges = ${total:,.2f}")

if st.button("Predict churn", type="primary"):
    inputs = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
        "InternetService": internet, "OnlineSecurity": online_sec, "OnlineBackup": online_bak,
        "DeviceProtection": device, "TechSupport": tech, "StreamingTV": stream_tv,
        "StreamingMovies": stream_mv, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
    }
    features = build_features(inputs, columns)
    proba = float(model.predict_proba(features)[:, 1][0])

    st.divider()
    st.metric("Churn probability", f"{proba:.1%}")
    st.progress(min(max(proba, 0.0), 1.0))
    if proba >= threshold:
        st.error(f"⚠️ Likely to churn (probability {proba:.1%} ≥ threshold {threshold:.0%}). "
                 "Consider a retention offer.")
    else:
        st.success(f"✅ Likely to stay (probability {proba:.1%} < threshold {threshold:.0%}).")

    with st.expander("Features sent to the model"):
        st.dataframe(features.T.rename(columns={0: "value"}))

st.caption("Educational project built on the Telco Customer Churn dataset. "
           "Predictions are statistical estimates, not certainties.")
