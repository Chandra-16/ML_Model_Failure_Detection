import pandas as pd
from scipy.stats import ks_2samp

def detect_drift(train_data, new_data, threshold=0.05):
    drift_features = []

    for col in train_data.columns:
        stat, p_value = ks_2samp(train_data[col], new_data[col])

        if p_value < threshold:
            drift_features.append(col)

    return drift_features