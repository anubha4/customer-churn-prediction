# Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to leave (churn), with a Streamlit web app that explains each prediction.

**Live demo:** https://customer-churn-prediction-anubha.streamlit.app/

## Problem Statement
Keeping an existing customer is cheaper than acquiring a new one. This project estimates each customer's churn probability so a company can target retention offers.

## Dataset
- IBM Telco Customer Churn (public): https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- 7,043 customers, 21 columns (20 after dropping `customerID`): tenure, contract, internet service, charges, payment method, etc.
- Target: `Churn` (Yes/No). Class imbalance: only 26.5% of customers churn.

## Try the Demo
Open the live app, then:
1. Enter a short-tenure, month-to-month, fiber-optic customer and compare with a long-tenure, two-year-contract customer.
2. Open **Why this prediction?** to see which factors push the risk up or down.
3. Move the **decision threshold** slider to see how the risk label changes.
4. Use the **Business impact** section to test different offer costs and success rates.

## Approach
1. **Cleaning:** dropped `customerID`; `TotalCharges` blanks converted to NaN and imputed with the median inside the pipeline.
2. **Pipeline:** `ColumnTransformer` (median imputation + standard scaling for numeric features, one-hot encoding for categorical features) followed by the model, so preprocessing is fit on training data only (no data leakage).
3. **Hold-out test set:** 20% of the data is held out and used once, at the very end.
4. **Feature engineering experiment:** tested with cross-validation and kept only if it helped.
5. **Model comparison:** 5-fold stratified cross-validation of Logistic Regression (with and without class weights), Random Forest and Gradient Boosting on the remaining 80%.
6. **Tuning:** `GridSearchCV` (ROC-AUC) for Logistic Regression and Random Forest.
7. **Threshold selection:** chosen from out-of-fold predictions on the training portion, not from the test set.
8. **Calibration and business view:** checked that predicted probabilities are trustworthy and analysed an illustrative profit curve.

## App Screenshots
![High-risk customer](screenshots/risky_customer.png)
![Low-risk customer](screenshots/loyal_customer.png)

## Results

### Feature engineering (5-fold CV, Logistic Regression)
| Features | CV ROC-AUC | CV log loss |
|---|---|---|
| Original features | 0.8461 | 0.4167 |
| With engineered features | 0.8464 | 0.4152 |

Engineered features (number of add-on services, auto-pay, family size, tenure group) did not meaningfully help (ROC-AUC 0.8461 vs 0.8464), so the original features were kept.

### 5-fold cross-validation (training portion, mean +/- std)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| LogReg | 0.802 +/- 0.012 | 0.653 +/- 0.025 | 0.543 +/- 0.041 | 0.592 +/- 0.030 | 0.846 +/- 0.013 |
| LogReg (balanced) | 0.748 +/- 0.015 | 0.516 +/- 0.019 | 0.801 +/- 0.038 | 0.628 +/- 0.023 | 0.846 +/- 0.012 |
| RandomForest (balanced) | 0.774 +/- 0.011 | 0.566 +/- 0.018 | 0.641 +/- 0.033 | 0.601 +/- 0.024 | 0.823 +/- 0.011 |
| GradientBoosting (balanced) | 0.766 +/- 0.011 | 0.543 +/- 0.016 | 0.732 +/- 0.021 | 0.624 +/- 0.017 | 0.837 +/- 0.008 |

### Hyperparameter tuning
| Model | Best parameters | CV ROC-AUC before | CV ROC-AUC after |
|---|---|---|---|
| LogReg | C=10 | 0.846 | 0.846 |
| RandomForest (balanced) | max_depth=10, min_samples_leaf=10 | 0.823 | 0.848 |

### Threshold analysis (out-of-fold, tuned Logistic Regression)
| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.15 | 0.438 | 0.914 | 0.592 |
| 0.2 | 0.474 | 0.857 | 0.611 |
| 0.25 | 0.509 | 0.817 | 0.627 |
| 0.3 | 0.54 | 0.769 | 0.634 |
| 0.35 | 0.57 | 0.718 | 0.636 |
| 0.4 | 0.593 | 0.662 | 0.625 |
| 0.45 | 0.625 | 0.602 | 0.613 |
| 0.5 | 0.655 | 0.548 | 0.597 |
| 0.55 | 0.69 | 0.486 | 0.57 |
| 0.6 | 0.712 | 0.398 | 0.511 |
| 0.65 | 0.755 | 0.308 | 0.438 |
| 0.7 | 0.777 | 0.212 | 0.333 |

Chosen threshold: **0.35** (maximizes F1).

### Final evaluation on the untouched test set (1,409 customers)
| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| LogReg (tuned) | 0.5 | 0.806 | 0.657 | 0.559 | 0.604 | 0.841 |
| LogReg (balanced) | 0.5 | 0.738 | 0.504 | 0.783 | 0.614 | 0.841 |
| RandomForest (balanced, tuned) | 0.5 | 0.754 | 0.524 | 0.797 | 0.632 | 0.844 |
| GradientBoosting (balanced) | 0.5 | 0.752 | 0.523 | 0.743 | 0.614 | 0.833 |
| LogReg (tuned) | 0.35 | 0.766 | 0.545 | 0.711 | 0.617 | 0.841 |

![ROC curves](roc_curves.png)
![Confusion matrix](confusion_matrix_final.png)
![Calibration](calibration.png)
![Feature importance](permutation_importance.png)

### Illustrative business analysis
Assumptions (not real company data): a retention offer costs 50 currency units, saves 30% of the churners it targets, and protects 12 months of that customer's revenue. Net gain per 1,000 customers (out-of-fold):

| Strategy | Net gain per 1,000 customers |
|---|---|
| Offer to nobody | 0 |
| Offer to everyone | 21,512 |
| Model, F1 threshold (0.35) | 37,480 |
| Model, profit-maximizing threshold (0.26) | 39,266 |

Under these assumptions, using the model at the F1 threshold gains about 74% more than offering to everyone.

![Profit curve](profit_curve.png)

## Key Takeaways
- Only 26.5% of customers churn, so accuracy alone is misleading; precision, recall, F1 and ROC-AUC are reported too.
- Engineered features (number of add-on services, auto-pay, family size, tenure group) did not meaningfully help (ROC-AUC 0.8461 vs 0.8464), so the original features were kept.
- Class weighting changed cross-validated recall from 0.54 to 0.80 and precision from 0.65 to 0.52 at the default 0.5 threshold, while ROC-AUC stayed at 0.846. It shifts the precision/recall trade-off rather than improving the model's ranking ability. It also distorts probabilities (see the calibration chart), so the deployed model uses no class weights and a tuned threshold instead.
- All four models land within 0.025 ROC-AUC of each other, so a simple, interpretable model is a sensible choice here.
- After tuning, Random Forest reaches a cross-validated ROC-AUC of 0.848, slightly above Logistic Regression (0.846); the gap is within fold-to-fold variation, so the simpler, better-calibrated Logistic Regression was kept.
- **Deployed model:** tuned Logistic Regression (C=10) with threshold 0.35. Its probabilities are better calibrated than the class-weighted version (Brier score 0.139 vs 0.169, lower is better), so the percentage shown in the app can be read as a real probability; its cross-validated ROC-AUC is on par with the best model; and its coefficients allow per-customer explanations.
- On the test set at threshold 0.35: recall 0.71, precision 0.55, F1 0.62, ROC-AUC 0.841.
- Most influential features (permutation importance): tenure, InternetService, MonthlyCharges, Contract, StreamingMovies.
- The best threshold depends on business costs: under the assumptions above the profit-maximizing threshold is 0.26, versus 0.35 for F1. The app has a slider for this.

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
