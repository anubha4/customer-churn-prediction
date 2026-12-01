import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)

# 1. Load and clean (same as v1)
df = pd.read_csv("churn.csv")
df = df.drop("customerID", axis=1)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df = pd.get_dummies(df, drop_first=True)

# 2. Split and scale
X = df.drop("Churn", axis=1)
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 3. Train 4 models: baseline vs class_weight="balanced"
models = {
    "LogReg (baseline)": (LogisticRegression(max_iter=1000), True),
    "LogReg (balanced)": (LogisticRegression(max_iter=1000, class_weight="balanced"), True),
    "RandomForest (baseline)": (RandomForestClassifier(n_estimators=200, random_state=42), False),
    "RandomForest (balanced)": (RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42), False),
}

rows = []
fitted = {}
for name, (model, needs_scaling) in models.items():
    Xtr = X_train_s if needs_scaling else X_train
    Xte = X_test_s if needs_scaling else X_test
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    prob = model.predict_proba(Xte)[:, 1]
    rows.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 3),
        "Precision": round(precision_score(y_test, pred), 3),
        "Recall": round(recall_score(y_test, pred), 3),
        "F1": round(f1_score(y_test, pred), 3),
        "ROC-AUC": round(roc_auc_score(y_test, prob), 3),
    })
    fitted[name] = (model, Xte)

results = pd.DataFrame(rows)
print("\nModel comparison:\n")
print(results.to_string(index=False))
results.to_csv("model_comparison.csv", index=False)

# 4. Threshold tuning on balanced Logistic Regression
best_model, best_X = fitted["LogReg (balanced)"]
probs = best_model.predict_proba(best_X)[:, 1]
print("\nThreshold tuning (LogReg balanced):\n")
print("Threshold  Precision  Recall  F1")
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    p = (probs >= t).astype(int)
    print(f"{t:<10} {precision_score(y_test, p):<10.3f} {recall_score(y_test, p):<7.3f} {f1_score(y_test, p):.3f}")

# 5. Confusion matrix at default threshold
pred = (probs >= 0.5).astype(int)
ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                       display_labels=["Stayed", "Churned"]).plot()
plt.title("Confusion Matrix - LogReg (balanced)")
plt.savefig("confusion_matrix.png")
plt.clf()

# 6. Save model for the Streamlit app (next step)
joblib.dump({"model": best_model, "scaler": scaler, "columns": list(X.columns)},
            "churn_model.pkl")
print("\nSaved: model_comparison.csv, confusion_matrix.png, churn_model.pkl")