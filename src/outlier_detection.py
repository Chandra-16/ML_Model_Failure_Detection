from sklearn.ensemble import IsolationForest

def detect_outliers(train_data, new_data, contamination=0.05):
    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(train_data)
    predictions = model.predict(new_data)
    outliers = (predictions == -1).sum()
    return outliers