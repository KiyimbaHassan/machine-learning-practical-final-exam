# ============================================
# HOUSE PRICE PREDICTION PROJECT (FIXED CODE)
# ============================================

# ----------- IMPORT LIBRARIES -----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Ensure plots display
plt.style.use('default')

# ----------- LOAD DATASET -----------
df = pd.read_csv("kc_house_data.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())


# ----------- DATA CLEANING (FIXED) -----------

# Drop unnecessary columns
if "id" in df.columns:
    df = df.drop("id", axis=1)

# Convert date column safely
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors='coerce')
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df = df.drop("date", axis=1)

# Handle missing values
print("\nMissing values before:")
print(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True)

print("\nMissing values after:")
print(df.isnull().sum())

# Remove duplicates
before_shape = df.shape
df = df.drop_duplicates()
after_shape = df.shape

print("\nShape before:", before_shape)
print("Shape after:", after_shape)


# ----------- FEATURE SCALING (FIXED) -----------
X = df.drop("price", axis=1)
y = df["price"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ----------- TRAIN-TEST SPLIT -----------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)


# ----------- TARGET DISTRIBUTION -----------
plt.figure()
sns.histplot(y, kde=True)
plt.title("Price Distribution")
plt.show()


# ----------- SCATTER PLOTS -----------
plt.figure()
sns.scatterplot(x=df["sqft_living"], y=df["price"])
plt.title("sqft_living vs price")
plt.show()

plt.figure()
sns.scatterplot(x=df["bedrooms"], y=df["price"])
plt.title("bedrooms vs price")
plt.show()


# ----------- CORRELATION MATRIX -----------
plt.figure(figsize=(12,8))
corr = df.corr()
sns.heatmap(corr, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

print("\nTop correlations with price:")
print(corr["price"].sort_values(ascending=False))


# ----------- OUTLIER DETECTION -----------
plt.figure()
sns.boxplot(x=df["price"])
plt.title("Price Outliers")
plt.show()

plt.figure()
sns.boxplot(x=df["sqft_living"])
plt.title("sqft_living Outliers")
plt.show()


# ----------- MODEL TRAINING -----------

# Linear Regression
start = time.time()
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_time = time.time() - start

y_pred_lr = lr.predict(X_test)

# Decision Tree
start = time.time()
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
dt_time = time.time() - start

y_pred_dt = dt.predict(X_test)


# ----------- PREDICTED VS ACTUAL PLOT -----------
plt.figure()
plt.scatter(y_test, y_pred_lr, label="Linear Regression", alpha=0.5)
plt.scatter(y_test, y_pred_dt, label="Decision Tree", alpha=0.5)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.legend()
plt.title("Predicted vs Actual")
plt.show()


# ----------- COMPARISON TABLE -----------
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Linear Prediction": y_pred_lr,
    "Tree Prediction": y_pred_dt
})

print("\nComparison Table:")
print(comparison.head())


# ----------- MODEL EVALUATION -----------
def evaluate(y_true, y_pred):
    return {
        "MSE": mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }

lr_metrics = evaluate(y_test, y_pred_lr)
dt_metrics = evaluate(y_test, y_pred_dt)

print("\nLinear Regression Metrics:", lr_metrics)
print("Decision Tree Metrics:", dt_metrics)


# ----------- RESIDUAL ANALYSIS -----------
residuals = y_test - y_pred_lr

plt.figure()
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution (Linear Regression)")
plt.show()


# ----------- ERROR ANALYSIS -----------
errors = abs(y_test - y_pred_lr)
large_errors = errors.sort_values(ascending=False).head()

print("\nLargest Errors:")
print(large_errors)


# ----------- CROSS VALIDATION -----------
scores = cross_val_score(lr, X_scaled, y, cv=5, scoring='r2')

print("\nCross-validation R2 scores:", scores)
print("Mean:", scores.mean())
print("Std:", scores.std())


# ----------- IMPROVEMENT (LOG TRANSFORMATION) -----------
y_log = np.log1p(y)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_log, test_size=0.2, random_state=42
)

lr.fit(X_train, y_train)
y_pred_log = lr.predict(X_test)

print("\nImproved R2 (log target):", r2_score(y_test, y_pred_log))


# ----------- TRAINING TIME COMPARISON -----------
print("\nTraining Time:")
print("Linear Regression:", lr_time)
print("Decision Tree:", dt_time)


# ----------- FINAL SUMMARY -----------
print("\nSUMMARY:")
print("- Strong predictors: sqft_living, grade, bathrooms")
print("- Linear Regression is faster and simpler")
print("- Decision Tree captures nonlinear patterns but may overfit")
print("- Log transformation improves performance")