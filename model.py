import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
# Load dataset
df = pd.read_csv("data/advertising.csv")
# Remove unwanted column if present
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)
print("First 5 Rows:")
print(df.head())
# Features and target
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Train model
model = LinearRegression()
model.fit(X_train, y_train)
# Predict
y_pred = model.predict(X_test)
# Evaluation
print("\nR2 Score:")
print(round(r2_score(y_test, y_pred), 4))
print("\nMean Absolute Error:")
print(round(mean_absolute_error(y_test, y_pred), 4))
# Save model
joblib.dump(model, "sales_model.pkl")
print("\nModel saved as sales_model.pkl")
# Sample prediction
sample = [[230.1, 37.8, 69.2]]
prediction = model.predict(sample)
print("\nPredicted Sales:")
print(round(prediction[0], 2))