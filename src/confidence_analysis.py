import numpy as np

def prediction_confidence(model, new_data):
    probs = model.predict_proba(new_data)
    max_probs = np.max(probs, axis=1)
    avg_confidence = np.mean(max_probs)
    return avg_confidence