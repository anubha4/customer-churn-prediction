import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn_features import BASE_NUMERIC, add_features, make_pipeline


def fake_customers(n=300, seed=0):
    rng = np.random.default_rng(seed)
    pick = lambda opts: rng.choice(opts, n)
    tenure = rng.integers(0, 73, n)
    monthly = rng.uniform(18, 119, n).round(2)
    df = pd.DataFrame({
        "gender": pick(["Male", "Female"]), "SeniorCitizen": pick([0, 1]),
        "Partner": pick(["Yes", "No"]), "Dependents": pick(["Yes", "No"]),
        "tenure": tenure, "PhoneService": pick(["Yes", "No"]),
        "MultipleLines": pick(["No", "Yes", "No phone service"]),
        "InternetService": pick(["DSL", "Fiber optic", "No"]),
        "OnlineSecurity": pick(["Yes", "No"]), "OnlineBackup": pick(["Yes", "No"]),
        "DeviceProtection": pick(["Yes", "No"]), "TechSupport": pick(["Yes", "No"]),
        "StreamingTV": pick(["Yes", "No"]), "StreamingMovies": pick(["Yes", "No"]),
        "Contract": pick(["Month-to-month", "One year", "Two year"]),
        "PaperlessBilling": pick(["Yes", "No"]),
        "PaymentMethod": pick(["Electronic check", "Mailed check",
                               "Bank transfer (automatic)", "Credit card (automatic)"]),
        "MonthlyCharges": monthly, "TotalCharges": (tenure * monthly).round(2),
    })
    df.loc[:4, "TotalCharges"] = np.nan  # blanks in the real data
    y = pd.Series(rng.integers(0, 2, n))
    return df, y


def test_add_features_creates_expected_columns():
    df, _ = fake_customers()
    out = add_features(df)
    for col in ["NumServices", "AutoPay", "FamilyCount", "TenureGroup"]:
        assert col in out.columns
    assert out["NumServices"].between(0, 6).all()
    assert set(out["AutoPay"].unique()) <= {0, 1}
    assert out["FamilyCount"].between(0, 2).all()


def test_tenure_groups_are_assigned_correctly():
    df, _ = fake_customers(10)
    df["tenure"] = [0, 12, 13, 24, 25, 48, 49, 72, 1, 30]
    groups = add_features(df)["TenureGroup"].tolist()
    assert groups == ["0-12", "0-12", "13-24", "13-24", "25-48", "25-48", "49+", "49+", "0-12", "25-48"]


@pytest.mark.parametrize("use_fe", [False, True])
def test_pipeline_fits_and_returns_probabilities(use_fe):
    X, y = fake_customers()
    cats = [c for c in X.columns if c not in BASE_NUMERIC]
    pipe = make_pipeline(LogisticRegression(max_iter=500), cats, use_fe=use_fe).fit(X, y)
    prob = pipe.predict_proba(X)[:, 1]
    assert prob.shape == (len(X),)
    assert ((prob >= 0) & (prob <= 1)).all()


def test_unseen_category_does_not_crash():
    X, y = fake_customers()
    cats = [c for c in X.columns if c not in BASE_NUMERIC]
    pipe = make_pipeline(LogisticRegression(max_iter=500), cats, use_fe=True).fit(X, y)
    new = X.iloc[[0]].copy()
    new["Contract"] = "Five year"  # never seen in training
    assert 0 <= pipe.predict_proba(new)[0, 1] <= 1
