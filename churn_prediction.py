# Customer Churn Prediction - Final Improved Version

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# 2. LOAD DATA
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("First 5 rows of the dataset:")
print(data.head())

# 3. DATA PREPROCESSING
data = data.drop("customerID", axis=1)

data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

data = data.dropna()

data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

# Select features
X = data[[
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "SeniorCitizen"
]]

# Convert categorical to numeric
X = pd.get_dummies(X)

# Target
y = data["Churn"]

# 4. TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. FEATURE SCALING (for Logistic Regression)
scaler = StandardScaler()
X_train_lr = scaler.fit_transform(X_train)
X_test_lr = scaler.transform(X_test)

# Random Forest uses unscaled data
X_train_rf = X_train
X_test_rf = X_test

# 6. MODEL TRAINING

# Logistic Regression
lr = LogisticRegression(max_iter=300)
lr.fit(X_train_lr, y_train)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_rf, y_train)

# 7. PREDICTIONS
pred_lr = lr.predict(X_test_lr)
pred_rf = rf.predict(X_test_rf)

# 8. EVALUATION

print("\n--- Logistic Regression ---")
acc_lr = accuracy_score(y_test, pred_lr)
f1_lr = f1_score(y_test, pred_lr)
print("Accuracy:", round(acc_lr, 3))
print("Precision:", round(precision_score(y_test, pred_lr), 3))
print("Recall:", round(recall_score(y_test, pred_lr), 3))
print("F1 Score:", round(f1_lr, 3))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred_lr))

print("\n--- Random Forest ---")
acc_rf = accuracy_score(y_test, pred_rf)
f1_rf = f1_score(y_test, pred_rf)
print("Accuracy:", round(acc_rf, 3))
print("Precision:", round(precision_score(y_test, pred_rf), 3))
print("Recall:", round(recall_score(y_test, pred_rf), 3))
print("F1 Score:", round(f1_rf, 3))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred_rf))

# 9. MODEL COMPARISON (based on F1 Score)

print("\n----- Model Comparison -----")

print(f"Logistic Regression F1: {round(f1_lr,3)}")
print(f"Random Forest F1: {round(f1_rf,3)}")

if f1_rf > f1_lr:
    print("Random Forest performs better based on F1 Score")
    best_model = rf
else:
    print("Logistic Regression performs better based on F1 Score")
    best_model = lr

print("\nNote: F1 Score is used because it balances precision and recall.")

# 10. SAMPLE PREDICTION

print("\nUsing best model for prediction...")

sample = pd.DataFrame({
    "tenure": [12],
    "MonthlyCharges": [70],
    "TotalCharges": [840],
    "Contract": ["Month-to-month"],
    "InternetService": ["Fiber optic"],
    "PaymentMethod": ["Electronic check"],
    "SeniorCitizen": [0]
})

# Convert sample same as training
sample = pd.get_dummies(sample)
sample = sample.reindex(columns=X.columns, fill_value=0)

# Apply scaling only if Logistic Regression is used
if best_model == lr:
    sample_scaled = scaler.transform(sample)
    prediction = best_model.predict(sample_scaled)
else:
    prediction = best_model.predict(sample)

print("\n----- Customer Churn Prediction -----")
print("Predicted Churn:", "Yes" if prediction[0] == 1 else "No")

print("\nNote: Recall is important because missing a churn customer can lead to business loss.")