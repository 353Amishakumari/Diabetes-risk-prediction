# Diabetes Risk Prediction Model

## Dataset
Pima Indians Diabetes Dataset (UCI Machine Learning Repository)

## Objective
Predict diabetes risk using machine learning models and analyze fairness.

## Models Used
1. Logistic Regression
2. Random Forest

## Sensitive Variables
- Age
- BMI

## Fairness Analysis
Model performance is compared across:
- Age Groups
- BMI Groups

## How to Run

1. Install requirements:
   pip install -r requirements.txt

2. Run baseline model:
   python train_model1.py

3. Run advanced model:
   python train_model2.py

4. Run fairness check:
   python fairness_check.py
