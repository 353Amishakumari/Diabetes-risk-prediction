import numpy as np
import pandas as pd

def preprocess_data(data):
    # Replace invalid zeros with NaN
    cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    data[cols] = data[cols].replace(0, np.nan)

    # Fill missing values with median
    data.fillna(data.median(), inplace=True)

    return data


def create_age_groups(age_column):
    return pd.cut(
        age_column,
        bins=[20, 35, 50, 80],
        labels=["20-35", "36-50", "51+"]
    )


def create_bmi_groups(bmi_column):
    return pd.cut(
        bmi_column,
        bins=[0, 18.5, 25, 30, 60],
        labels=["Underweight", "Normal", "Overweight", "Obese"]
    )
