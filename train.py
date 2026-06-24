import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("student-scores-predictor.csv")

X = data[["Hours"]]
y = data["Scores"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "student_score_model.pkl")

print("Model saved successfully!")