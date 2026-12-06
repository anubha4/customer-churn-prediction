"""
Customer Churn Prediction - final version (v3)

What this script does
1. Holds out a 20% test set that is touched only once, at the very end.
2. Tests whether engineered features help (5-fold CV) and keeps them only if they do.
3. Compares 4 models with 5-fold cross-validation on the remaining 80%.
4. Tunes Logistic Regression and Random Forest with GridSearchCV.
5. Picks the decision threshold from out-of-fold predictions (not from the test set).
6. Runs an illustrative profit analysis, checks probability calibration, evaluates once
   on the test set, and saves charts, the model for the Streamlit app, requirements.txt
   and a README.md filled with the real results.

Run:  python churn_prediction_v3.py      (churn.csv must be in the same folder)
"""
import glob
import os
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             brier_score_loss, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)

from churn_features import BASE_NUMERIC, make_pipeline

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
LIVE_DEMO_URL = "https://customer-churn-prediction-anubha.streamlit.app/"  # shown at the top of the README

# Illustrative business assumptions for the profit analysis (change them to explore)
OFFER_SUCCESS_RATE = 0.30   # share of targeted churners a retention offer actually saves
OFFER_COST = 50             # cost of one retention offer (currency units)
REVENUE_MONTHS = 12         # months of revenue protected when a customer is saved


def metrics(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, prob),
    }


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def pkg_version(import_name):
    try:
        return __import__(import_name).__version__
    except Exception:
        return None


def clean(params):
    return ", ".join(f"{k.replace('model__', '')}={v}" for k, v in params.items())


def main():
    # ------------------------------------------------------------------ data
    df = pd.read_csv("churn.csv").drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks -> NaN
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop(columns=["Churn"])
    categorical = [c for c in X.columns if c not in BASE_NUMERIC]
    n_rows, n_cols = df.shape
    churn_rate = y.mean()
    print(f"Data: {n_rows} rows, {n_cols} columns, churn rate {churn_rate:.1%}")

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ----------------------------------------- 1. do engineered features help?
    print("\n[1/6] Testing engineered features (5-fold CV, Logistic Regression)...")
    fe_rows, fe_auc = [], {}
    for label, flag in [("Original features", False), ("With engineered features", True)]:
        res = cross_validate(make_pipeline(LogisticRegression(max_iter=2000), categorical, flag),
                             X_dev, y_dev, cv=cv, n_jobs=-1,
                             scoring={"auc": "roc_auc", "ll": "neg_log_loss"})
        fe_auc[flag] = res["test_auc"].mean()
        fe_rows.append({"Features": label, "CV ROC-AUC": round(res["test_auc"].mean(), 4),
                        "CV log loss": round(-res["test_ll"].mean(), 4)})
    fe_df = pd.DataFrame(fe_rows)
    use_fe = fe_auc[True] - fe_auc[False] > 0.001
    print(fe_df.to_string(index=False))
    print("Engineered features:", "KEPT" if use_fe else "not used (no meaningful gain)")
    fe_df.to_csv("feature_engineering_results.csv", index=False)

    def pipe(model):
        return make_pipeline(model, categorical, use_fe)

    # ------------------------------------------- 2. cross-validated comparison
    print("\n[2/6] 5-fold cross-validation of 4 models (a minute or two)...")
    candidates = {
        "LogReg": LogisticRegression(max_iter=2000),
        "LogReg (balanced)": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest (balanced)": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE),
        "GradientBoosting (balanced)": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_STATE),
    }
    scoring = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
               "F1": "f1", "ROC-AUC": "roc_auc"}
    cv_rows, cv_means = [], {}
    for name, model in candidates.items():
        res = cross_validate(pipe(model), X_dev, y_dev, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"Model": name}
        cv_means[name] = {}
        for label in scoring:
            vals = res[f"test_{label}"]
            row[label] = f"{vals.mean():.3f} +/- {vals.std():.3f}"
            cv_means[name][label] = vals.mean()
        cv_rows.append(row)
    cv_df = pd.DataFrame(cv_rows)
    print(cv_df.to_string(index=False))
    cv_df.to_csv("model_comparison_cv.csv", index=False)

    # ------------------------------------------------ 3. hyperparameter tuning
    print("\n[3/6] Hyperparameter tuning with GridSearchCV...")
    lr_grid = GridSearchCV(pipe(LogisticRegression(max_iter=2000)),
                           {"model__C": [0.01, 0.1, 1, 10]},
                           scoring="roc_auc", cv=cv, n_jobs=-1).fit(X_dev, y_dev)
    rf_grid = GridSearchCV(
        pipe(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    random_state=RANDOM_STATE)),
        {"model__max_depth": [6, 10, None], "model__min_samples_leaf": [1, 5, 10]},
        scoring="roc_auc", cv=cv, n_jobs=-1).fit(X_dev, y_dev)
    tune_df = pd.DataFrame([
        {"Model": "LogReg", "Best parameters": clean(lr_grid.best_params_),
         "CV ROC-AUC before": round(cv_means["LogReg"]["ROC-AUC"], 3),
         "CV ROC-AUC after": round(lr_grid.best_score_, 3)},
        {"Model": "RandomForest (balanced)", "Best parameters": clean(rf_grid.best_params_),
         "CV ROC-AUC before": round(cv_means["RandomForest (balanced)"]["ROC-AUC"], 3),
         "CV ROC-AUC after": round(rf_grid.best_score_, 3)},
    ])
    print(tune_df.to_string(index=False))
    tune_df.to_csv("tuning_results.csv", index=False)
    lr_best, rf_best = lr_grid.best_estimator_, rf_grid.best_estimator_

    # ------------------------------ 4. choose threshold on out-of-fold predictions
    print("\n[4/6] Choosing the decision threshold from out-of-fold predictions...")
    oof = cross_val_predict(lr_best, X_dev, y_dev, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    rows = []
    for t in np.round(np.arange(0.15, 0.71, 0.05), 2):
        m = metrics(y_dev, oof, t)
        rows.append({"Threshold": t, "Precision": m["Precision"], "Recall": m["Recall"], "F1": m["F1"]})
    thr_df = pd.DataFrame(rows)
    best_t = float(thr_df.loc[thr_df["F1"].idxmax(), "Threshold"])
    thr_out = thr_df.copy()
    for c in ["Precision", "Recall", "F1"]:
        thr_out[c] = thr_out[c].round(3)
    print(thr_out.to_string(index=False))
    print(f"Chosen threshold (max F1 on out-of-fold predictions): {best_t:.2f}")
    thr_out.to_csv("threshold_analysis.csv", index=False)

    # Illustrative profit analysis (assumptions at the top of this file)
    gain = y_dev.values * OFFER_SUCCESS_RATE * X_dev["MonthlyCharges"].values * REVENUE_MONTHS - OFFER_COST
    grid_t = np.round(np.arange(0.05, 0.96, 0.01), 2)
    profit = np.array([gain[oof >= t].sum() for t in grid_t]) / len(y_dev) * 1000
    profit_t = float(grid_t[profit.argmax()])
    profit_at_f1 = float(gain[oof >= best_t].sum() / len(y_dev) * 1000)
    profit_best = float(profit.max())
    profit_all = float(gain.sum() / len(y_dev) * 1000)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(grid_t, profit, color="#6366f1")
    ax.axvline(best_t, color="#dc2626", ls="--", label=f"F1 threshold ({best_t:.2f})")
    ax.axvline(profit_t, color="#16a34a", ls="--", label=f"Profit-max threshold ({profit_t:.2f})")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Net gain per 1,000 customers")
    ax.set_title("Illustrative profit vs threshold (out-of-fold)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("profit_curve.png", dpi=120)
    plt.close()

    # ------------------------------------------------ 5. one-time test evaluation
    print("\n[5/6] Final evaluation on the untouched test set...")
    final_models = {
        "LogReg (tuned)": lr_best,
        "LogReg (balanced)": pipe(candidates["LogReg (balanced)"]).fit(X_dev, y_dev),
        "RandomForest (balanced, tuned)": rf_best,
        "GradientBoosting (balanced)": pipe(candidates["GradientBoosting (balanced)"]).fit(X_dev, y_dev),
    }
    test_rows, probs = [], {}
    for name, p in final_models.items():
        probs[name] = p.predict_proba(X_test)[:, 1]
        test_rows.append({"Model": name, "Threshold": 0.50, **metrics(y_test, probs[name])})
    lr_prob = probs["LogReg (tuned)"]
    final_metrics = metrics(y_test, lr_prob, best_t)
    test_rows.append({"Model": "LogReg (tuned)", "Threshold": best_t, **final_metrics})
    test_df = pd.DataFrame(test_rows)
    for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
        test_df[c] = test_df[c].round(3)
    print(test_df.to_string(index=False))
    test_df.to_csv("test_results.csv", index=False)

    brier_tuned = brier_score_loss(y_test, lr_prob)
    brier_bal = brier_score_loss(y_test, probs["LogReg (balanced)"])
    print(f"Brier score (lower is better): tuned {brier_tuned:.3f} vs balanced {brier_bal:.3f}")

    # ------------------------------------------------------------------ charts
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probs.items():
        RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC curves (test set)")
    plt.tight_layout()
    plt.savefig("roc_curves.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (lr_prob >= best_t).astype(int),
        display_labels=["Stayed", "Churned"], ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix (threshold {best_t:.2f})")
    plt.tight_layout()
    plt.savefig("confusion_matrix_final.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, label in [("LogReg (tuned)", f"LogReg (Brier {brier_tuned:.3f})"),
                        ("LogReg (balanced)", f"LogReg balanced (Brier {brier_bal:.3f})")]:
        frac, mean_pred = calibration_curve(y_test, probs[name], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfectly calibrated")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Actual churn rate")
    ax.set_title("Probability calibration (test set)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("calibration.png", dpi=120)
    plt.close()

    perm = permutation_importance(lr_best, X_test, y_test, scoring="roc_auc",
                                  n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
    top = imp.head(10)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    top[::-1].plot(kind="barh", ax=ax, color="#6366f1")
    ax.set_title("Top 10 features (permutation importance, drop in ROC-AUC)")
    plt.tight_layout()
    plt.savefig("permutation_importance.png", dpi=120)
    plt.close()

    # --------------------------------------------- 6. save model, requirements, README
    print("\n[6/6] Saving model, requirements.txt and README.md...")
    joblib.dump({"pipeline": lr_best, "threshold": best_t, "use_fe": bool(use_fe),
                 "sklearn_version": sklearn.__version__}, "churn_pipeline.pkl")
    reqs = []
    for pkg, imp_name in [("streamlit", "streamlit"), ("pandas", "pandas"),
                          ("scikit-learn", "sklearn"), ("joblib", "joblib"),
                          ("matplotlib", "matplotlib")]:
        v = pkg_version(imp_name)
        reqs.append(f"{pkg}=={v}" if v else pkg)
    with open("requirements.txt", "w") as f:
        f.write("\n".join(reqs) + "\n")

    write_readme(dict(
        n_rows=n_rows, n_cols=n_cols, churn_rate=churn_rate, fe_df=fe_df, use_fe=use_fe,
        fe_auc=fe_auc, cv_df=cv_df, cv_means=cv_means, tune_df=tune_df, thr_out=thr_out,
        test_df=test_df, best_t=best_t, fm=final_metrics, top=top, lr_params=lr_grid.best_params_,
        rf_tuned_auc=rf_grid.best_score_, n_test=len(y_test), brier_tuned=brier_tuned, brier_bal=brier_bal, profit_t=profit_t,
        profit_at_f1=profit_at_f1, profit_best=profit_best, profit_all=profit_all))
    print("\nDone. Saved: churn_pipeline.pkl, requirements.txt, README.md, result CSVs and charts "
          "(roc_curves, confusion_matrix_final, calibration, profit_curve, permutation_importance).")


def write_readme(r):
    cm = r["cv_means"]
    base, bal = cm["LogReg"], cm["LogReg (balanced)"]
    aucs = {k: v["ROC-AUC"] for k, v in cm.items()}
    aucs["RandomForest (balanced, tuned)"] = r["rf_tuned_auc"]
    best_name = max(aucs, key=aucs.get)
    spread = max(aucs.values()) - min(aucs.values())
    gap = aucs[best_name] - aucs["LogReg"]
    quality = ("its cross-validated ROC-AUC is on par with the best model" if gap <= 0.005 else
               f"its cross-validated ROC-AUC is within {gap:.3f} of the best model ({best_name})")
    if r["brier_tuned"] < r["brier_bal"]:
        deploy = (f"Its probabilities are better calibrated than the class-weighted version "
                  f"(Brier score {r['brier_tuned']:.3f} vs {r['brier_bal']:.3f}, lower is better), "
                  f"so the percentage shown in the app can be read as a real probability; {quality}; "
                  "and its coefficients allow per-customer explanations.")
    else:
        deploy = f"{quality.capitalize()}, and its coefficients allow per-customer explanations."
    if r["use_fe"]:
        fe_text = (f"Engineered features (number of add-on services, auto-pay, family size, tenure group) "
                   f"raised cross-validated ROC-AUC from {r['fe_auc'][False]:.4f} to {r['fe_auc'][True]:.4f} "
                   "and were kept.")
    else:
        fe_text = (f"Engineered features (number of add-on services, auto-pay, family size, tenure group) "
                   f"did not meaningfully help (ROC-AUC {r['fe_auc'][False]:.4f} vs {r['fe_auc'][True]:.4f}), "
                   "so the original features were kept.")
    top_feats = ", ".join(r["top"].index[:5])
    shots = sorted(glob.glob(os.path.join("screenshots", "*.png")))
    shots_md = ""
    if shots:
        shots_md = "## App Screenshots\n" + "\n".join(
            f"![{os.path.basename(s)}]({s.replace(os.sep, '/')})" for s in shots) + "\n\n"
    fm, bt = r["fm"], r["best_t"]
    live_line = f"**Live demo:** {LIVE_DEMO_URL}\n\n" if LIVE_DEMO_URL else ""
    try_md = (
        "## Try the Demo\n"
        "Open the live app, then:\n"
        "1. Enter a short-tenure, month-to-month, fiber-optic customer and compare with a long-tenure, two-year-contract customer.\n"
        "2. Open **Why this prediction?** to see which factors push the risk up or down.\n"
        "3. Move the **decision threshold** slider to see how the risk label changes.\n"
        "4. Use the **Business impact** section to test different offer costs and success rates.\n\n"
    ) if LIVE_DEMO_URL else ""
    uplift_line = ""
    if r["profit_all"] > 0 and r["profit_at_f1"] > r["profit_all"]:
        uplift_line = (f"Under these assumptions, using the model at the F1 threshold gains about "
                       f"{r['profit_at_f1'] / r['profit_all'] - 1:.0%} more than offering to everyone.\n\n")
    rf_line = ""
    if r["rf_tuned_auc"] > cm["LogReg"]["ROC-AUC"]:
        rf_line = (f"- After tuning, Random Forest reaches a cross-validated ROC-AUC of {r['rf_tuned_auc']:.3f}, "
                   f"slightly above Logistic Regression ({cm['LogReg']['ROC-AUC']:.3f}); the gap is within "
                   "fold-to-fold variation, so the simpler, better-calibrated Logistic Regression was kept.\n")

    readme = f"""# Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to leave (churn), with a Streamlit web app that explains each prediction.

{live_line}## Problem Statement
Keeping an existing customer is cheaper than acquiring a new one. This project estimates each customer's churn probability so a company can target retention offers.

## Dataset
- IBM Telco Customer Churn (public): https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- {r['n_rows']:,} customers, {r['n_cols'] + 1} columns ({r['n_cols']} after dropping `customerID`): tenure, contract, internet service, charges, payment method, etc.
- Target: `Churn` (Yes/No). Class imbalance: only {r['churn_rate']:.1%} of customers churn.

{try_md}{shots_md}## Approach
1. **Cleaning:** dropped `customerID`; `TotalCharges` blanks converted to NaN and imputed with the median inside the pipeline.
2. **Pipeline:** `ColumnTransformer` (median imputation + standard scaling for numeric features, one-hot encoding for categorical features) followed by the model, so preprocessing is fit on training data only (no data leakage).
3. **Hold-out test set:** 20% of the data is held out and used once, at the very end.
4. **Feature engineering experiment:** tested with cross-validation and kept only if it helped.
5. **Model comparison:** 5-fold stratified cross-validation of Logistic Regression (with and without class weights), Random Forest and Gradient Boosting on the remaining 80%.
6. **Tuning:** `GridSearchCV` (ROC-AUC) for Logistic Regression and Random Forest.
7. **Threshold selection:** chosen from out-of-fold predictions on the training portion, not from the test set.
8. **Calibration and business view:** checked that predicted probabilities are trustworthy and analysed an illustrative profit curve.

## Results

### Feature engineering (5-fold CV, Logistic Regression)
{md_table(r['fe_df'])}

{fe_text}

### 5-fold cross-validation (training portion, mean +/- std)
{md_table(r['cv_df'])}

### Hyperparameter tuning
{md_table(r['tune_df'])}

### Threshold analysis (out-of-fold, tuned Logistic Regression)
{md_table(r['thr_out'])}

Chosen threshold: **{bt:.2f}** (maximizes F1).

### Final evaluation on the untouched test set ({r['n_test']:,} customers)
{md_table(r['test_df'])}

![ROC curves](roc_curves.png)
![Confusion matrix](confusion_matrix_final.png)
![Calibration](calibration.png)
![Feature importance](permutation_importance.png)

### Illustrative business analysis
Assumptions (not real company data): a retention offer costs {OFFER_COST} currency units, saves {OFFER_SUCCESS_RATE:.0%} of the churners it targets, and protects {REVENUE_MONTHS} months of that customer's revenue. Net gain per 1,000 customers (out-of-fold):

| Strategy | Net gain per 1,000 customers |
|---|---|
| Offer to nobody | 0 |
| Offer to everyone | {r['profit_all']:,.0f} |
| Model, F1 threshold ({bt:.2f}) | {r['profit_at_f1']:,.0f} |
| Model, profit-maximizing threshold ({r['profit_t']:.2f}) | {r['profit_best']:,.0f} |

{uplift_line}![Profit curve](profit_curve.png)

## Key Takeaways
- Only {r['churn_rate']:.1%} of customers churn, so accuracy alone is misleading; precision, recall, F1 and ROC-AUC are reported too.
- {fe_text}
- Class weighting changed cross-validated recall from {base['Recall']:.2f} to {bal['Recall']:.2f} and precision from {base['Precision']:.2f} to {bal['Precision']:.2f} at the default 0.5 threshold, while ROC-AUC moved from {base['ROC-AUC']:.3f} to {bal['ROC-AUC']:.3f}. It shifts the precision/recall trade-off rather than improving the model's ranking ability. It also distorts probabilities (see the calibration chart), so the deployed model uses no class weights and a tuned threshold instead.
- All four models land within {spread:.3f} ROC-AUC of each other, so a simple, interpretable model is a sensible choice here.
{rf_line}- **Deployed model:** tuned Logistic Regression ({clean(r['lr_params'])}) with threshold {bt:.2f}. {deploy}
- On the test set at threshold {bt:.2f}: recall {fm['Recall']:.2f}, precision {fm['Precision']:.2f}, F1 {fm['F1']:.2f}, ROC-AUC {fm['ROC-AUC']:.3f}.
- Most influential features (permutation importance): {top_feats}.
- The best threshold depends on business costs: under the assumptions above the profit-maximizing threshold is {r['profit_t']:.2f}, versus {bt:.2f} for F1. The app has a slider for this.

## Project Structure
```
churn_prediction.py       # v1: baseline models, EDA charts
churn_prediction_v2.py    # v2: class weights, threshold analysis
churn_prediction_v3.py    # v3 (final): pipeline, CV, tuning, calibration, README generation
churn_features.py         # shared feature engineering and pipeline builder
app.py                    # Streamlit web app
churn_pipeline.pkl        # trained pipeline used by the app
tests/                    # unit tests (run with: pytest)
.github/workflows/        # CI: runs the tests on every push
requirements.txt
```

## How to Run
```
pip install -r requirements.txt
# download churn.csv from Kaggle (link above) into this folder
python churn_prediction_v3.py     # trains everything, saves churn_pipeline.pkl and charts
streamlit run app.py              # launches the web app
pytest                            # runs the tests (pip install pytest first)
```

## Limitations
- The IBM Telco dataset is a fictional sample dataset, so results will not transfer directly to a real company.
- The business analysis uses illustrative assumptions, not real costs or revenues.
- Monthly charges, total charges, tenure and the add-on service columns are strongly related, so individual coefficients (for example MonthlyCharges) should not be read in isolation, and the app can be given combinations that rarely occur in real data (such as fiber optic with a very low bill).
- `TotalCharges` is estimated as tenure x monthly charges in the app.
- No time-based validation (the data has no dates); a real deployment would validate on later months.

## Future Improvements
- SHAP values for richer per-customer explanations
- Real retention-offer costs and customer lifetime value

## Author
Anubha Mittal | [GitHub](https://github.com/anubha4) | [LinkedIn](https://linkedin.com/in/anubha-mittal04)
"""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme)


if __name__ == "__main__":
    main()
