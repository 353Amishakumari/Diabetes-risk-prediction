import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from utils import preprocess_data, create_age_groups, create_bmi_groups

# Load dataset
data = pd.read_csv("data/diabetes.csv")

# Preprocess
data = preprocess_data(data)

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Overall Model Performance")
print(classification_report(y_test, y_pred))

# Create fairness dataframe
test_df = X_test.copy()
test_df["Actual"] = y_test.values
test_df["Predicted"] = y_pred

# Age fairness
test_df["Age_Group"] = create_age_groups(test_df["Age"])

print("\nPerformance by Age Group")
print(test_df.groupby("Age_Group")[["Actual", "Predicted"]].mean())

# BMI fairness
test_df["BMI_Group"] = create_bmi_groups(test_df["BMI"])

print("\nPerformance by BMI Group")
print(test_df.groupby("BMI_Group")[["Actual", "Predicted"]].mean())
