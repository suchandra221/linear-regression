import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


sales = pd.read_csv("train.csv")
holidays = pd.read_csv("holidays_events.csv")

print(sales.head())
print(holidays.head())

sales["date"] = pd.to_datetime(sales["date"], dayfirst=True, errors="coerce")
holidays["date"] = pd.to_datetime(holidays["date"], dayfirst=True, errors="coerce")

holidays["is_holiday"] = 1

holidays = holidays[["date", "is_holiday"]]

holidays = holidays.drop_duplicates("date")

df = pd.merge(sales, holidays, on="date", how="left")

df["is_holiday"] = df["is_holiday"].fillna(0)

df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["dayofweek"] = df["date"].dt.dayofweek

df = df.drop(["date", "id"], axis=1, errors="ignore")

df = pd.get_dummies(df, drop_first=True)

df = df.dropna()

X = df.drop("sales", axis=1)
y = df["sales"]

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Evaluation:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

sample = X_test.iloc[0:1]
prediction = model.predict(sample)

print("\nPredicted Sales:", prediction[0])
print("Actual Sales:", y_test.iloc[0])