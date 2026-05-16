# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("car data.csv")

print(df.head())

# -----------------------------------
# Data Preprocessing

# Drop Car_Name (not useful)
df = df.drop("Car_Name", axis=1)

# Create new feature: Car Age
df["Current_Year"] = 2024
df["Car_Age"] = df["Current_Year"] - df["Year"]
df = df.drop(["Year", "Current_Year"], axis=1)

# Encode categorical data
df = pd.get_dummies(df, drop_first=True)

# -----------------------------------
# Split data
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------------
# Model Training
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor()
model.fit(X_train, y_train)

# -----------------------------------
# Prediction
y_pred = model.predict(X_test)
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("🔹 Model Performance:")
print("R2 Score:", round(r2, 4))
print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))

plt.figure()
sns.scatterplot(x=y_test, y=y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.show()

errors = y_test - y_pred

plt.figure()
sns.histplot(errors, kde=True)
plt.title("Error Distribution")
plt.xlabel("Prediction Error")
plt.show()

importance = model.feature_importances_
features = X.columns

imp_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

plt.figure()
sns.barplot(x="Importance", y="Feature", data=imp_df)
plt.title("Feature Importance")
plt.show()

print("\nTop Important Features:\n", imp_df.head())

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nSample Predictions:\n", results.head(10))
# -----------------------------------
# Evaluation
from sklearn.metrics import r2_score, mean_absolute_error

print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# -----------------------------------
# 📊 Visualization: Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.show()

# -----------------------------------
# 📊 Feature Importance
importance = model.feature_importances_
features = X.columns

plt.figure()
sns.barplot(x=importance, y=features)
plt.title("Feature Importance")
plt.show()