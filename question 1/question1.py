import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer   
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)

# ================================
# PART A: DATA PREPARATION
# ================================

df = pd.read_csv("Telco-Customer-Churn.csv")

print("\nFirst 10 rows:\n", df.head(10))
print("\nDataset Info:\n")
print(df.info())
print("\nShape:", df.shape)

# Handle missing values
print("\nMissing values BEFORE:\n", df.isnull().sum())

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

print("\nMissing values AFTER:\n", df.isnull().sum())

# Encode categorical variables
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df_encoded = pd.get_dummies(df.drop('customerID', axis=1), drop_first=True)

print("\nEncoded sample:\n", df_encoded.head())

# Feature scaling
scaler = StandardScaler()
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])

# Train-test split
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#  Handle remaining NaNs
imputer = SimpleImputer(strategy='mean')
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ================================
# PART B: EDA
# ================================

sns.scatterplot(x='tenure', y='MonthlyCharges', hue='Churn', data=df)
plt.title("Tenure vs Monthly Charges")
plt.show()

sns.scatterplot(x='tenure', y='TotalCharges', hue='Churn', data=df)
plt.title("Tenure vs Total Charges")
plt.show()

plt.figure(figsize=(12, 8))
sns.heatmap(df_encoded.corr(), cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title("Monthly Charges vs Churn")
plt.show()

sns.boxplot(x='Churn', y='tenure', data=df)
plt.title("Tenure vs Churn")
plt.show()

# ================================
# PART C: MODEL TRAINING
# ================================

# Logistic Regression
start = time.time()
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_time = time.time() - start
y_pred_lr = lr.predict(X_test)

# KNN
start = time.time()
knn3 = KNeighborsClassifier(n_neighbors=3)
knn3.fit(X_train, y_train)
knn3_time = time.time() - start
y_pred_knn3 = knn3.predict(X_test)

start = time.time()
knn5 = KNeighborsClassifier(n_neighbors=5)
knn5.fit(X_train, y_train)
knn5_time = time.time() - start
y_pred_knn5 = knn5.predict(X_test)

# Decision Tree
start = time.time()
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
dt_time = time.time() - start
y_pred_dt = dt.predict(X_test)

print("\nTraining Times:")
print(f"Logistic Regression: {lr_time:.4f}s")
print(f"KNN (k=3): {knn3_time:.4f}s")
print(f"KNN (k=5): {knn5_time:.4f}s")
print(f"Decision Tree: {dt_time:.4f}s")

results = pd.DataFrame({
    'Actual': y_test.values,
    'LR': y_pred_lr,
    'KNN3': y_pred_knn3,
    'KNN5': y_pred_knn5,
    'DT': y_pred_dt
})

print("\nPrediction Comparison:\n", results.head())

# ================================
# PART D: ENSEMBLE
# ================================

hard_vote = VotingClassifier(
    estimators=[('lr', lr), ('knn', knn5), ('dt', dt)],
    voting='hard'
)
hard_vote.fit(X_train, y_train)
y_pred_hard = hard_vote.predict(X_test)

soft_vote = VotingClassifier(
    estimators=[('lr', lr), ('knn', knn5), ('dt', dt)],
    voting='soft'
)
soft_vote.fit(X_train, y_train)
y_pred_soft = soft_vote.predict(X_test)

stack = StackingClassifier(
    estimators=[('lr', lr), ('knn', knn5), ('dt', dt)],
    final_estimator=LogisticRegression()
)
stack.fit(X_train, y_train)
y_pred_stack = stack.predict(X_test)

# ================================
# PART E: EVALUATION
# ================================

def evaluate(y_true, y_pred):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred)
    }

metrics = pd.DataFrame({
    'Logistic Regression': evaluate(y_test, y_pred_lr),
    'KNN (k=3)': evaluate(y_test, y_pred_knn3),
    'KNN (k=5)': evaluate(y_test, y_pred_knn5),
    'Decision Tree': evaluate(y_test, y_pred_dt),
    'Hard Voting': evaluate(y_test, y_pred_hard),
    'Soft Voting': evaluate(y_test, y_pred_soft),
    'Stacking': evaluate(y_test, y_pred_stack)
}).T

print("\nModel Performance:\n", metrics)

ConfusionMatrixDisplay.from_predictions(y_test, y_pred_lr)
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

y_prob = lr.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle='--')
plt.title("ROC Curve - Logistic Regression")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

cm = confusion_matrix(y_test, y_pred_lr)
print("\nConfusion Matrix:\n", cm)

print("\nObservation:")
print("False negatives (missed churners) are critical as they represent lost customers.")