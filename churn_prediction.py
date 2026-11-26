import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# 1. Load data
df = pd.read_csv("churn.csv")
print(df.shape)
print(df.head())

# 2. Clean data
df = df.drop("customerID", axis=1)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# 3. EDA
sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Churn by Contract Type")
plt.savefig("churn_by_contract.png")
plt.clf()

sns.boxplot(x="Churn", y="tenure", data=df)
plt.title("Tenure vs Churn")
plt.savefig("tenure_vs_churn.png")
plt.clf()

sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.savefig("charges_vs_churn.png")
plt.clf()

# 4. Encode categorical columns
df = pd.get_dummies(df, drop_first=True)

# 5. Split and scale
X = df.drop("Churn", axis=1)
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 6. Train models
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_s, y_train)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# 7. Evaluate
for name, model, Xt in [("Logistic Regression", lr, X_test_s),
                        ("Random Forest", rf, X_test)]:
    pred = model.predict(Xt)
    print(f"\n{name}")
    print("Accuracy :", round(accuracy_score(y_test, pred), 3))
    print("Precision:", round(precision_score(y_test, pred), 3))
    print("Recall   :", round(recall_score(y_test, pred), 3))
    print(classification_report(y_test, pred))

# 8. Top features driving churn
importances = pd.Series(rf.feature_importances_, index=X.columns)
top = importances.sort_values(ascending=False).head(10)
print("\nTop 10 features:\n", top)
top.plot(kind="barh")
plt.title("Top 10 Churn Drivers")
plt.tight_layout()
plt.savefig("feature_importance.png")