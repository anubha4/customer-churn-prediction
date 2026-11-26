# Customer Churn Prediction

Predicts which telecom customers are likely to leave, using Python and Scikit-learn.

## Dataset
IBM Telco Customer Churn dataset (public, via Kaggle): 7,043 customers, 21 columns.

## Steps
1. Data cleaning: fixed missing TotalCharges, dropped customerID, encoded categorical columns
2. EDA: churn by contract type, tenure and monthly charges
3. Models: Logistic Regression and Random Forest
4. Evaluation: accuracy, precision, recall

## Results
| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 80.7% | 0.658 | 0.567 |
| Random Forest | 79.0% | 0.634 | 0.495 |

## Key findings
Customers with short tenure, high monthly charges, fiber optic internet and month-to-month contracts churn more.

## How to run
pip install pandas scikit-learn matplotlib seaborn
Download the dataset from Kaggle, save as churn.csv, then run: python churn_prediction.py

## Tech
Python, Pandas, Scikit-learn, Matplotlib, Seaborn
