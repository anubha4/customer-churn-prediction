import os

import joblib
import pandas as pd
import streamlit as st

import churn_features  # noqa: F401  (needed to load the saved pipeline)

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

# ---------- Styling ----------
st.markdown(
    """
<style>
.block-container {padding-top: 1.5rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg, #4f46e5, #7c3aed 60%, #db2777);
       padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 22px;}
.hero h1 {margin: 0; font-size: 2rem; color: white;}
.hero p {margin: 6px 0 0 0; opacity: 0.92; font-size: 1rem; color: white;}
.card {background: #ffffff; border-radius: 16px; padding: 22px;
       box-shadow: 0 4px 18px rgba(31, 41, 55, 0.08); margin-bottom: 18px;}
.card h3 {margin-top: 0; font-size: 1.05rem; color: #374151;}
.pill {display: inline-block; padding: 6px 16px; border-radius: 999px;
       font-weight: 700; color: white; font-size: 0.95rem;}
.factor {display: flex; justify-content: space-between; padding: 7px 0;
         border-bottom: 1px solid #eef0f4; font-size: 0.95rem; color: #374151;}
.up {color: #dc2626; font-weight: 600;}
.down {color: #16a34a; font-weight: 600;}
.small {color: #6b7280; font-size: 0.85rem;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    return joblib.load("churn_pipeline.pkl")


def predict_with_factors(pipe, raw_row):
    """Churn probability plus each active feature's contribution (coefficient x value)."""
    X_raw = pd.DataFrame([raw_row])
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["model"]
    Xt = pipe[:-1].transform(X_raw)  # every step except the final model
    prob = float(clf.predict_proba(Xt)[0, 1])
    names = prep.get_feature_names_out()
    contrib = pd.Series(clf.coef_[0] * Xt[0], index=names)
    # numeric features always; categories only if the customer actually has them
    keep = [n for n, v in zip(names, Xt[0]) if n.startswith("num__") or v == 1]
    contrib = contrib[keep]
    return prob, contrib[contrib.abs() > 1e-9]


def nice_name(name):
    name = name.split("__", 1)[-1]
    return name.replace("_", ": ", 1) if "_" in name else name


def gauge_html(prob, color):
    deg = int(prob * 360)
    return (
        f'<div style="width:190px;height:190px;border-radius:50%;margin:auto;'
        f"background:conic-gradient({color} {deg}deg,#e5e7eb 0);"
        f'display:flex;align-items:center;justify-content:center;">'
        f'<div style="width:140px;height:140px;border-radius:50%;background:#ffffff;'
        f'display:flex;flex-direction:column;align-items:center;justify-content:center;">'
        f'<span style="font-size:34px;font-weight:800;color:{color};">{prob:.0%}</span>'
        f'<span style="font-size:12px;color:#6b7280;">churn probability</span>'
        f"</div></div>"
    )


if not os.path.exists("churn_pipeline.pkl"):
    st.error("churn_pipeline.pkl not found. Run `python churn_prediction_v3.py` first.")
    st.stop()

bundle = load_bundle()
pipe = bundle["pipeline"]
default_threshold = min(0.9, max(0.1, round(bundle["threshold"] / 0.05) * 0.05))

# ---------- Header ----------
st.markdown(
    '<div class="hero"><h1>📉 Customer Churn Predictor</h1>'
    "<p>Estimate how likely a telecom customer is to leave, and see which factors "
    "drive the risk. Tuned, calibrated Logistic Regression trained on 7,043 customers.</p></div>",
    unsafe_allow_html=True,
)

# ---------- Sidebar inputs ----------
with st.sidebar:
    st.header("Customer details")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.slider("Monthly charges", 18.0, 120.0, 70.0, step=0.5)
    st.caption("Tip: in real data a higher bill usually means more services (fiber optic, streaming). Choose values that make sense together.")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"])

    with st.expander("More details (optional)"):
        gender = st.selectbox("Gender", ["Female", "Male"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])

    st.divider()
    threshold = st.slider(
        "Decision threshold", 0.1, 0.9, float(default_threshold), step=0.05,
        help="Lower = catch more churners but raise more false alarms. "
             f"Default is the value chosen in cross-validation ({bundle['threshold']:.2f}).",
    )

# ---------- Prediction (updates live) ----------
raw_row = {
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "tenure": tenure,
    "MonthlyCharges": monthly,
    "TotalCharges": round(tenure * monthly, 2),  # estimated: tenure x monthly
    "gender": gender, "Partner": partner, "Dependents": dependents,
    "PhoneService": phone, "MultipleLines": multiple,
    "InternetService": internet, "OnlineSecurity": security,
    "OnlineBackup": backup, "DeviceProtection": protection,
    "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies,
    "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
}
prob, contrib = predict_with_factors(pipe, raw_row)

if prob >= threshold:
    level, color, advice = "HIGH RISK", "#dc2626", (
        "This customer is likely to leave. Consider a retention offer such as a "
        "discount or a move to a longer-term contract.")
elif prob >= threshold - 0.15:
    level, color, advice = "MEDIUM RISK", "#f59e0b", (
        "This customer is close to the risk threshold. A proactive check-in or a "
        "small loyalty offer could help.")
else:
    level, color, advice = "LOW RISK", "#16a34a", (
        "This customer is unlikely to leave right now. No action needed.")

labels = {
    "num__tenure": f"Tenure ({tenure} months)",
    "num__MonthlyCharges": f"Monthly charges ({monthly:.0f})",
    "num__TotalCharges": "Total charges (estimated)",
    "num__SeniorCitizen": "Senior citizen",
    "num__NumServices": "Number of add-on services",
    "num__AutoPay": "Auto-pay enabled",
    "num__FamilyCount": "Family (partner / dependents)",
}
raise_risk = contrib.sort_values(ascending=False).head(4)
lower_risk = contrib.sort_values().head(4)

tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Model performance"])

with tab1:
    left, right = st.columns([1, 1.15])
    with left:
        st.markdown(
            '<div class="card"><h3>Churn probability</h3>'
            + gauge_html(prob, color)
            + f'<div style="text-align:center;margin-top:16px;">'
            f'<span class="pill" style="background:{color};">{level}</span></div>'
            f'<p class="small" style="text-align:center;margin-top:10px;">'
            f"Threshold: {threshold:.2f}</p></div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f'<div class="card"><h3>Recommended action</h3><p>{advice}</p></div>',
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Tenure", f"{tenure} mo")
        m2.metric("Monthly", f"{monthly:.0f}")
        m3.metric("Internet", internet)

    st.markdown("#### Why this prediction?")
    c1, c2 = st.columns(2)
    with c1:
        rows = "".join(
            f'<div class="factor"><span>{labels.get(k, nice_name(k))}</span>'
            f'<span class="up">+{v:.2f}</span></div>'
            for k, v in raise_risk.items() if v > 0
        ) or '<p class="small">No factors pushing risk up.</p>'
        st.markdown(f'<div class="card"><h3>🔺 Raising churn risk</h3>{rows}</div>',
                    unsafe_allow_html=True)
    with c2:
        rows = "".join(
            f'<div class="factor"><span>{labels.get(k, nice_name(k))}</span>'
            f'<span class="down">{v:.2f}</span></div>'
            for k, v in lower_risk.items() if v < 0
        ) or '<p class="small">No factors pulling risk down.</p>'
        st.markdown(f'<div class="card"><h3>🔻 Lowering churn risk</h3>{rows}</div>',
                    unsafe_allow_html=True)
    st.caption(
        "Factor scores are the Logistic Regression coefficient times the feature value "
        "(standardized for numeric features). Positive scores push towards churn. "
        "TotalCharges is estimated as tenure x monthly charges."
    )

    with st.expander("💰 Business impact of a retention offer (illustrative)"):
        b1, b2, b3 = st.columns(3)
        success = b1.slider("Offer success rate", 0.05, 0.90, 0.30, step=0.05)
        months = b2.slider("Months of revenue protected", 3, 24, 12)
        cost = b3.slider("Offer cost", 0, 200, 50, step=5)
        net = prob * success * monthly * months - cost
        st.metric("Expected net gain of making this customer an offer", f"{net:,.0f}")
        st.caption(
            "Expected gain = churn probability x offer success rate x monthly charges x months "
            "protected - offer cost. These inputs are assumptions, not real company data."
        )

with tab2:
    st.markdown("#### Cross-validated model comparison")
    if os.path.exists("model_comparison_cv.csv"):
        st.dataframe(pd.read_csv("model_comparison_cv.csv"), hide_index=True,
                     width="stretch")
    st.markdown("#### Final test-set results")
    if os.path.exists("test_results.csv"):
        st.dataframe(pd.read_csv("test_results.csv"), hide_index=True,
                     width="stretch")
    else:
        st.info("Run churn_prediction_v3.py to generate the result tables.")
    st.markdown(
        "- Only about 26% of customers churn, so accuracy alone is misleading.\n"
        "- The threshold was chosen from out-of-fold predictions, not from the test set.\n"
        "- The model uses no class weights, so the probability shown is well calibrated.\n"
        "- Class weighting shifts the precision/recall trade-off rather than improving "
        "overall ranking ability (ROC-AUC)."
    )
    img1, img2 = st.columns(2)
    if os.path.exists("roc_curves.png"):
        img1.image("roc_curves.png", caption="ROC curves (test set)")
    if os.path.exists("calibration.png"):
        img2.image("calibration.png", caption="Probability calibration (test set)")
    img3, img4 = st.columns(2)
    if os.path.exists("confusion_matrix_final.png"):
        img3.image("confusion_matrix_final.png", caption="Confusion matrix (chosen threshold)")
    if os.path.exists("profit_curve.png"):
        img4.image("profit_curve.png", caption="Illustrative profit vs threshold")
    if os.path.exists("permutation_importance.png"):
        st.image("permutation_importance.png", caption="Permutation importance", width=600)
