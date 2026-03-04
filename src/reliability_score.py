def compute_reliability(drift_features, total_features, outliers, total_samples, confidence):

    drift_score = 1 - (len(drift_features) / total_features)
    outlier_score = 1 - (outliers / total_samples)
    confidence_score = confidence
    reliability = (
        0.4 * drift_score +
        0.3 * outlier_score +
        0.3 * confidence_score
    )

    return {
    "reliability_score": float(reliability),
    "drift_score": float(drift_score),
    "outlier_score": float(outlier_score),
    "confidence_score": float(confidence_score)
}