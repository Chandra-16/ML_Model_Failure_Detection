import pandas as pd
import numpy as np

def preprocess_data(df):
    df = df.replace("?", np.nan)
    df = df.dropna()

    if "income" in df.columns:
        df = df.drop("income", axis=1)
    df = pd.get_dummies(df)

    return df