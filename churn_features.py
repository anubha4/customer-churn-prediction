"""Shared feature engineering and pipeline builder (used by the training script and the app)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

BASE_NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
ENG_NUMERIC = ["NumServices", "AutoPay", "FamilyCount"]
ENG_CATEGORICAL = ["TenureGroup"]
SERVICE_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(df):
    """Add simple domain features. Works on raw customer rows."""
    out = df.copy()
    out["NumServices"] = (out[SERVICE_COLS] == "Yes").sum(axis=1)
    out["AutoPay"] = out["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
    out["FamilyCount"] = (out["Partner"] == "Yes").astype(int) + (out["Dependents"] == "Yes").astype(int)
    out["TenureGroup"] = pd.cut(out["tenure"], bins=[-1, 12, 24, 48, 1000],
                                labels=["0-12", "13-24", "25-48", "49+"]).astype(str)
    return out


def make_pipeline(model, base_categorical, use_fe=False):
    """Preprocessing + model in one object, so scaling/encoding are fit on training data only."""
    numeric = BASE_NUMERIC + (ENG_NUMERIC if use_fe else [])
    categorical = list(base_categorical) + (ENG_CATEGORICAL if use_fe else [])
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    prep = ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    steps = []
    if use_fe:
        steps.append(("features", FunctionTransformer(add_features)))
    steps += [("prep", prep), ("model", model)]
    return Pipeline(steps)
