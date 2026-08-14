import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score



df = pd.read_csv("dataset.csv")

print("Dataset:")
print(df)



print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing numerical values if present
df = df.fillna(df.mean(numeric_only=True))



X = df[["Experience", "Test_Score", "Interview_Score"]]

y = df["Salary"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:")
print(X_train)

print("\nTesting data:")
print(X_test)



model = LinearRegression()



model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("\nActual Salary:")
print(y_test.values)

print("\nPredicted Salary:")
print(y_pred)




rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("-----------------------")
print("RMSE:", rmse)
print("R2 Score:", r2)



print("\nModel Coefficients:")
print("Experience:", model.coef_[0])
print("Test Score:", model.coef_[1])
print("Interview Score:", model.coef_[2])

print("\nIntercept:", model.intercept_)



joblib.dump(model, "salary_model.pkl")

print("\nModel saved successfully as salary_model.pkl")