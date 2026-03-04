
```markdown
# ML Model Failure Detection Dashboard

A **Machine Learning Monitoring Dashboard** built using **Streamlit** that detects potential model failures in production by analyzing:

- **Data Drift**
- **Outliers / Anomalies**
- **Prediction Confidence**

The system computes a **Model Reliability Score** and provides a visual monitoring dashboard for analyzing the health of machine learning models.

---

## Overview

Machine learning models deployed in production can degrade over time due to changes in incoming data. This project provides a **monitoring layer** that helps detect such failures early.

The dashboard analyzes incoming datasets against the training dataset and provides:

- A **Reliability Gauge**
- **Drift Detection Alerts**
- **Outlier Analysis**
- **Prediction Confidence Score**
- **Model Health Status**

---

## Features

### Model Reliability Monitoring
Displays a reliability score derived from multiple indicators:
- Drift score
- Outlier score
- Prediction confidence

### Drift Detection
Detects features whose distributions have shifted compared to the training data.

### Outlier Detection
Identifies anomalies in incoming data using Isolation Forest.

### Prediction Confidence Analysis
Measures the model's average prediction confidence to detect uncertainty.

### Interactive Dashboard
The monitoring results are displayed in an interactive **Streamlit dashboard**.

---

## Dashboard Preview

The dashboard provides:

- Reliability gauge
- Model health status
- Drift detection alerts
- Outlier analysis
- Model metrics overview

---

## Project Structure

```

ML_Model_Failure_Detection
│
├── app
│   └── streamlit_app.py
│
├── src
│   ├── preprocessing.py
│   ├── drift_detection.py
│   ├── outlier_detection.py
│   ├── confidence_analysis.py
│   └── reliability_score.py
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

````

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Chandra-16/ML_Model_Failure_Detection.git
cd ML_Model_Failure_Detection
````

Create a virtual environment:

```bash
conda create -n ml_monitoring python=3.10
conda activate ml_monitoring
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Streamlit dashboard:

```bash
streamlit run app/streamlit_app.py
```

The dashboard will open in your browser:

```
http://localhost:8501
```

---

## Usage

1. Upload the **training dataset**
2. Upload the **incoming dataset**
3. Upload the **trained model (.pkl)**

Click **Analyze Model** to generate the monitoring report.

The system will display:

* Reliability score
* Drift alerts
* Outlier statistics
* Confidence score

---

## Reliability Score Calculation

The reliability score is computed using:

```
Reliability Score =
 0.4 × Drift Score +
 0.3 × Outlier Score +
 0.3 × Prediction Confidence
```

### Interpretation

| Score       | Model Health |
| ----------- | ------------ |
| > 0.85      | Healthy      |
| 0.70 – 0.85 | Monitor      |
| < 0.70      | Critical     |

---

## Technologies Used

* **Python**
* **Streamlit**
* **Scikit-learn**
* **Pandas**
* **NumPy**
* **Plotly**

---

## Future Improvements

* Feature drift visualizations
* Time-series monitoring of model health
* Automated retraining alerts
* Integration with ML pipelines

---

## Author

**M. Prabhath Chandra**

GitHub:
[https://github.com/Chandra-16](https://github.com/Chandra-16)

---

## License

This project is open-source and available under the MIT License.

```
---