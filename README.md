# ML Model Failure Detection Dashboard

An interactive **Machine Learning Monitoring Dashboard** built with **Streamlit** to detect potential failures in deployed ML models.

The system analyzes incoming data against the training data to identify issues such as **data drift, anomalies, and low prediction confidence**, and computes an overall **Model Reliability Score**.

This project demonstrates how a monitoring layer can be built to maintain the reliability of machine learning models in production.

---

## Problem Statement

Machine learning models deployed in production often degrade over time due to changes in real-world data. This phenomenon is known as **model drift**.

Without monitoring, these failures can go unnoticed and lead to poor predictions.

This project implements a monitoring system that helps detect such issues by analyzing:

- Data distribution changes
- Outliers in incoming data
- Model prediction confidence

---

## Features

### Model Reliability Score
Calculates an overall reliability score using:

- Drift score
- Outlier score
- Prediction confidence

This score indicates the current health of the deployed model.

### Data Drift Detection
Detects features whose distributions have changed compared to the training dataset.

### Outlier Detection
Identifies anomalies in incoming data using **Isolation Forest**.

### Prediction Confidence Monitoring
Measures the model’s confidence in its predictions to detect uncertain outputs.

### Interactive Monitoring Dashboard
All monitoring metrics are displayed through a **Streamlit dashboard** including:

- Reliability Gauge
- Model Health Status
- Drift Alerts
- Outlier Analysis
- Key Model Metrics

---

## Dashboard

The dashboard provides a quick overview of model health including:

- Model reliability gauge
- Model status (Healthy / Monitor / Critical)
- Drift detection alerts
- Outlier statistics
- Model performance metrics

---
## Project Structure

```
ML_Model_Failure_Detection
│
├── app
│   └── streamlit_app.py        # Streamlit dashboard application
│
├── src
│   ├── preprocessing.py        # Data preprocessing utilities
│   ├── drift_detection.py      # Data drift detection logic
│   ├── outlier_detection.py    # Anomaly detection
│   ├── confidence_analysis.py  # Prediction confidence analysis
│   └── reliability_score.py    # Reliability score calculation
│
├── data
│   ├── raw
│   └── processed
│
├── models
│   └── baseline_model.pkl
│
├── requirements.txt
└── README.md
```
---

## Installation

Clone the repository

git clone https://github.com/Chandra-16/ML_Model_Failure_Detection.git

cd ML_Model_Failure_Detection


Create a virtual environment

conda create -n ml_monitoring python=3.10

conda activate ml_monitoring


Install dependencies

pip install -r requirements.txt

---

## Running the Application

Start the Streamlit dashboard

streamlit run app/streamlit_app.py


The application will open in your browser at

http://localhost:8501

---

## Usage

1. Upload the **training dataset**
2. Upload the **incoming dataset**
3. Upload the **trained model (.pkl)**

Click **Analyze Model** to run the monitoring pipeline.

The system will generate:

- Model reliability score
- Drift detection alerts
- Outlier analysis
- Prediction confidence score

---

## Reliability Score Formula

The overall reliability score is calculated using:

Reliability Score =
0.4 × Drift Score +
0.3 × Outlier Score +
0.3 × Prediction Confidence


### Score Interpretation

Score > 0.85 → Model Healthy  
Score 0.70 – 0.85 → Monitor Closely  
Score < 0.70 → Model Failure Risk

---

## Technologies Used

Python  
Streamlit  
Scikit-learn  
Pandas  
NumPy  
Plotly  

---

## Future Improvements

- Feature drift visualization charts
- Continuous monitoring pipeline
- Model retraining alerts
- Integration with MLOps pipelines
- Time-series tracking of model reliability

---

## Author

M. Prabhath Chandra

GitHub  
https://github.com/Chandra-16
