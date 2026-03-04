import streamlit as st
import pandas as pd
import joblib
import sys
import os
import plotly.graph_objects as go

# ------------------ Page Config ------------------
st.set_page_config(page_title="ML Monitoring", layout="wide", initial_sidebar_state="expanded")

# ------------------ CSS Styling (Modern Dark Slate Theme) ------------------
st.markdown("""
<style>
    /* Global Typography & Background */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Roboto', sans-serif;
    }
    
    .stApp {
        background-color: #0d1117; /* Deep slate/black */
        color: #c9d1d9;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    /* Main Title & Subtitle */
    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.5px;
        margin-bottom: 5px;
        margin-top: -20px;
    }
    .subtitle {
        text-align: center;
        font-size: 16px;
        font-weight: 400;
        color: #8b949e;
        margin-bottom: 40px;
    }

    /* Metric Cards Styling */
    [data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    [data-testid="stMetricValue"] {
        color: #ffffff;
        font-size: 32px;
        font-weight: 600;
    }

    /* Analyze Button Styling */
    div.stButton {
        display: flex;
        justify-content: center;
    }
    div.stButton > button {
        background-color: #238636; /* Professional green */
        color: white;
        border-radius: 8px;
        padding: 10px 40px;
        font-size: 16px;
        font-weight: 600;
        border: 1px solid rgba(240, 246, 252, 0.1);
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:hover {
        background-color: #2ea043;
        border-color: #8b949e;
        transform: translateY(-2px);
    }
    
    /* Section Headers */
    .section-header {
        font-size: 20px;
        font-weight: 600;
        color: #ffffff;
        margin-top: 20px;
        margin-bottom: 15px;
        border-bottom: 1px solid #30363d;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ------------------ Helper Functions ------------------
def reliability_gauge(score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        number={'suffix': "%", 'font': {'size': 48, 'color': 'white', 'family': 'Inter'}},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#8b949e"},
            'bar': {'color': "rgba(0,0,0,0)"},
            'bgcolor': "#0d1117",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 70], 'color': "#da3633"},   # Soft Red
                {'range': [70, 85], 'color': "#d29922"},  # Soft Amber
                {'range': [85, 100], 'color': "#238636"}  # Soft Green
            ],
            'threshold': {
                'line': {'color': "white", 'width': 5},
                'thickness': 0.75,
                'value': score * 100
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=10, r=10, t=10, b=10) 
    )
    return fig

# ------------------ Path Imports ------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from src.drift_detection import detect_drift
    from src.outlier_detection import detect_outliers
    from src.confidence_analysis import prediction_confidence
    from src.reliability_score import compute_reliability
    from src.preprocessing import preprocess_data
except ImportError:
    pass

# ------------------ UI Layout ------------------
st.markdown('<div class="main-title">ML Model Monitoring</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Real-time Drift Detection & Reliability Analysis</div>', unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.markdown("### 📁 Data Input")
train_file = st.sidebar.file_uploader("1. Training Dataset", type=["csv"])
new_file = st.sidebar.file_uploader("2. Incoming Dataset", type=["csv"])
model_file = st.sidebar.file_uploader("3. Model (.pkl)", type=["pkl"])

# --- Action Button ---
st.write("") # Spacer
center_button = st.columns([2,1,2])[1]
with center_button:
    analyze = st.button("Analyze Model", use_container_width=True)
st.write("") # Spacer

# ------------------ Logic Execution ------------------
if analyze:
    if train_file and new_file and model_file:
        
        # ------------------ Load and preprocess data ------------------

        train_data = pd.read_csv(train_file)
        new_data = pd.read_csv(new_file)

        train_data = preprocess_data(train_data)
        new_data = preprocess_data(new_data)

        # Align feature columns with training data
        new_data = new_data.reindex(columns=train_data.columns, fill_value=0)

        # ------------------ Load trained model ------------------

        model = joblib.load(model_file)

        # ------------------ Run monitoring checks ------------------

        drift_features = detect_drift(train_data, new_data)

        outliers = detect_outliers(train_data, new_data)

        confidence = prediction_confidence(model, new_data)

        # ------------------ Compute reliability metrics ------------------

        results = compute_reliability(
            drift_features=drift_features,
            total_features=train_data.shape[1],
            outliers=outliers,
            total_samples=len(new_data),
            confidence=confidence
        )

        score = results["reliability_score"]

        total_samples = len(new_data)

        st.divider()
        
        # ==========================================
        # ROW 1: Gauge & Status Overview
        # ==========================================
        # Adjusted column ratio to properly balance the Gauge and the Status Text
        top_col1, top_col2 = st.columns([1.2, 1], gap="large")
        
        with top_col1:
            st.plotly_chart(reliability_gauge(score), use_container_width=True)
        
        with top_col2:
            st.markdown('<div class="section-header" style="margin-top:0;">Status Overview</div>', unsafe_allow_html=True)
            
            if score > 0.85:
                st.success("🟢 **Model Healthy** \nReliability is within optimal parameters.")
            elif score > 0.70:
                st.warning("🟡 **Monitor Closely** \nMinor drift or outliers detected.")
            else:
                st.error("🔴 **Critical Alert** \nModel reliability is compromised.")
            
            st.markdown(f"**Total Reliability:** {score*100:.1f}%")
            st.progress(score)

        st.write("") # Spacer
        
        # ==========================================
        # ROW 2: Model Metrics (Cards)
        # ==========================================
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.metric("Drift Score", f"{results['drift_score']:.2f}")
        with m_col2:
            st.metric("Outlier Score", f"{results['outlier_score']:.2f}")
        with m_col3:
            st.metric("Confidence Score", f"{results['confidence_score']:.2f}")

        st.write("")
        # ==========================================
        # ROW 3: Detailed Breakdown
        # ==========================================
        d_col1, d_col2 = st.columns(2, gap="large")
        
        with d_col1:
            st.markdown('<div class="section-header">🔍 Drift Detection</div>', unsafe_allow_html=True)
            if drift_features:
                for feature in drift_features:
                    st.warning(f"⚠️ Drift detected in: **{feature}**")
            else:
                st.success("✅ No feature drift detected.")

        with d_col2:
            st.markdown('<div class="section-header">📉 Outlier Analysis</div>', unsafe_allow_html=True)
            st.info(f"**{outliers}** anomalies detected out of **{total_samples}** samples in the current batch.")

    else:
        st.info("👋 Please upload the Training Data, Incoming Data, and Model file in the sidebar to begin.")