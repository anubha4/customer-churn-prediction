# Customer Churn Prediction

A machine learning project that predicts which telecom customers are likely to leave the company (churn), built with Python and Scikit-learn.

## Problem Statement
Retaining an existing customer is cheaper than acquiring a new one. This project identifies customers at risk of churning so that a company can offer them targeted retention deals.

## Dataset
- IBM Telco Customer Churn dataset (public): https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- 7,043 customers, 21 columns (tenure, contract type, internet service, monthly charges, payment method, etc.)
- Target: `Churn` (Yes/No)
- Class imbalance: only about 26% of customers churn

## Approach
1. **Data cleaning:** dropped `customerID`, converted `TotalCharges` to numeric (blank values filled with the median), encoded `Churn` as 1/0
2. **EDA:** visualized churn against contract type, tenure and monthly charges
3. **Encoding:** one-hot encoding for categorical columns
4. **Split and scaling:** 80/20 stratified train-test split, `StandardScaler` for Logistic Regression
5. **Models:** Logistic Regression and Random Forest, each with and without class weighting
6. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix and threshold analysis

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.807 | 0.658 | 0.567 | 0.609 | 0.842 |
| Logistic Regression (balanced) | 0.739 | 0.505 | 0.781 | 0.613 | 0.841 |
| Random Forest (baseline) | 0.790 | 0.634 | 0.495 | 0.556 | 0.826 |
| Random Forest (balanced) | 0.776 | 0.568 | 0.655 | 0.609 | 0.828 |

### Threshold analysis (Logistic Regression, balanced)

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.3 | 0.428 | 0.925 | 0.585 |
| 0.4 | 0.464 | 0.866 | 0.604 |
| 0.5 | 0.505 | 0.781 | 0.613 |
| 0.6 | 0.541 | 0.706 | 0.613 |
| 0.7 | 0.598 | 0.602 | 0.600 |

## Key Takeaways
- Because only about 26% of customers churn, accuracy alone is misleading, so precision, recall and ROC-AUC were also used.
- Class weighting raised churn recall from 57% to 78%, at the cost of lower precision (0.66 to 0.51).
- ROC-AUC stayed around 0.84, which shows that class weighting shifts the precision/recall trade-off rather than improving the model's overall ranking ability.
- The threshold can be chosen by the business depending on whether missing a churner or sending a wrong offer is more costly.
- Top features in the Random Forest: TotalCharges, tenure, MonthlyCharges, Fiber optic internet service, Electronic check payment and two-year contract.

## Project Structure
```
churn_prediction.py      # baseline models, EDA charts, feature importance
churn_prediction_v2.py   # class weights, ROC-AUC, threshold tuning, confusion matrix
model_comparison.csv     # results table
*.png                    # charts
```

## How to Run
1. Download the dataset from Kaggle and save it as `churn.csv` in the project folder.
2. Install dependencies:
   ```
   pip install pandas scikit-learn matplotlib seaborn joblib
   ```
3. Run:
   ```
   python churn_prediction.py
   python churn_prediction_v2.py
   ```

## Tech Stack
Python, Pandas, Scikit-learn, Matplotlib, Seaborn

## Future Improvements
- Hyperparameter tuning with GridSearchCV and cross-validation
- Try XGBoost and SMOTE
- Streamlit web app for live predictions
- Model explainability with SHAP

## Author
Anubha Mittal | [GitHub](https://github.com/anubha4) | [LinkedIn](https://linkedin.com/in/anubha-mittal04)
