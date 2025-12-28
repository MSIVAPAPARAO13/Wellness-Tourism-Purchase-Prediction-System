# ======================================================
# 1. IMPORT LIBRARIES
# ======================================================
import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

# ======================================================
# 2. LOAD DATA
# ======================================================
df = pd.read_csv("Travel.csv")

# ======================================================
# 3. DATA CLEANING (PANDAS 3.0 SAFE)
# ======================================================
df["Gender"] = df["Gender"].replace("Fe Male", "Female")
df["MaritalStatus"] = df["MaritalStatus"].replace("Single", "Unmarried")

df["Age"] = df["Age"].fillna(df["Age"].median())
df["TypeofContact"] = df["TypeofContact"].fillna(df["TypeofContact"].mode()[0])
df["DurationOfPitch"] = df["DurationOfPitch"].fillna(df["DurationOfPitch"].median())
df["NumberOfFollowups"] = df["NumberOfFollowups"].fillna(df["NumberOfFollowups"].mode()[0])
df["PreferredPropertyStar"] = df["PreferredPropertyStar"].fillna(
    df["PreferredPropertyStar"].mode()[0]
)
df["NumberOfTrips"] = df["NumberOfTrips"].fillna(df["NumberOfTrips"].median())
df["NumberOfChildrenVisiting"] = df["NumberOfChildrenVisiting"].fillna(
    df["NumberOfChildrenVisiting"].mode()[0]
)
df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())

# Drop ID column
df = df.drop(columns=["CustomerID"])

# ======================================================
# 4. FEATURE ENGINEERING
# ======================================================
df["TotalVisiting"] = (
    df["NumberOfPersonVisiting"] + df["NumberOfChildrenVisiting"]
)

df = df.drop(
    columns=["NumberOfPersonVisiting", "NumberOfChildrenVisiting"]
)

# ======================================================
# 5. SPLIT INPUT & TARGET
# ======================================================
X = df.drop("ProdTaken", axis=1)
y = df["ProdTaken"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================================================
# 6. PREPROCESSING
# ======================================================
cat_features = X.select_dtypes(include="object").columns
num_features = X.select_dtypes(exclude="object").columns

preprocessor = ColumnTransformer(
    [
        ("onehot", OneHotEncoder(drop="first"), cat_features),
        ("scaler", StandardScaler(), num_features)
    ]
)

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# ======================================================
# 7. DEFINE MODELS
# ======================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )
}

# ======================================================
# 8. TRAIN & COMPARE MODELS
# ======================================================
results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "F1_Score": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob)
    })

results_df = pd.DataFrame(results).sort_values(
    by="ROC_AUC", ascending=False
)

print("\n📊 MODEL COMPARISON (TEST DATA)")
print(results_df)

# ======================================================
# 9. 🔍 OVERFITTING CHECK (Train vs Test ROC-AUC)
# ======================================================
print("\n🔍 OVERFITTING CHECK (Train vs Test ROC-AUC)")

for name, model in models.items():
    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    print(f"\n{name}")
    print("Train ROC-AUC:", roc_auc_score(y_train, train_prob))
    print("Test  ROC-AUC:", roc_auc_score(y_test, test_prob))

# ======================================================
# 10. FINAL MODEL (LOCKED)
# ======================================================
final_model_name = "XGBoost"
final_model = models[final_model_name]
final_model.fit(X_train, y_train)

print(f"\n🏆 FINAL SELECTED MODEL: {final_model_name}")

# ======================================================
# 11. ROC CURVE (FINAL MODEL)
# ======================================================
y_prob_final = final_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob_final)
roc_auc = roc_auc_score(y_test, y_prob_final)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"{final_model_name} (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], "r--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Final Model")
plt.legend(loc="lower right")
plt.grid()
plt.show()

from sklearn.metrics import classification_report

threshold = 0.35
y_prob = final_model.predict_proba(X_test)[:, 1]
y_pred_business = (y_prob >= threshold).astype(int)

print("\n📌 BUSINESS THRESHOLD RESULTS (0.35)")
print("F1:", f1_score(y_test, y_pred_business))
print("ROC AUC:", roc_auc_score(y_test, y_pred_business))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_business))


# ======================================================
# 12. SAVE FINAL MODEL & PREPROCESSOR
# ======================================================
os.makedirs("models", exist_ok=True)

with open("models/xgboost_model.pkl", "wb") as f:
    pickle.dump(final_model, f)

with open("models/preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

print("\n✅ XGBoost model and preprocessor saved successfully")
