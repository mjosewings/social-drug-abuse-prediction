"""
Streamlit dashboard: drug abuse risk from social media text.
Run: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Drug Abuse Risk Prediction", layout="wide")

st.title("Drug Abuse Risk Prediction from Social Media")
st.markdown("Analyze text for substance-use risk using NLP and ML. Upload data or enter sample text.")

# Sidebar: model and options
st.sidebar.header("Settings")
model_dir = ROOT / "models"
use_sentiment = st.sidebar.checkbox("Include sentiment features", value=True)

# Load predictor if model exists
predictor = None
if (model_dir / "classifier.joblib").exists():
    try:
        from src.models.predict import RiskPredictor
        predictor = RiskPredictor(model_dir)
        st.sidebar.success("Model loaded")
    except Exception as e:
        st.sidebar.warning(f"Could not load model: {e}")
else:
    st.sidebar.info("Train a model first (see README). No classifier found in `models/`.")

# Tabs: Single text | Batch upload | Trends
tab1, tab2, tab3 = st.tabs(["Single text", "Batch upload", "Trends & charts"])

with tab1:
    st.subheader("Analyze a single post")
    sample = "I've been struggling with cravings again. Two years sober and last night I almost relapsed."
    text = st.text_area("Paste social media text:", value=sample, height=120)
    if st.button("Predict risk", type="primary") and predictor and text.strip():
        pred = predictor.predict([text], include_sentiment=use_sentiment)[0]
        proba = predictor.predict_proba([text], include_sentiment=use_sentiment)[0]
        label = "At risk" if pred == 1 else "Non-risk"
        st.metric("Prediction", label)
        st.progress(float(proba[1]), text=f"P(at-risk): {proba[1]:.2%}")
    elif not predictor and text.strip():
        st.info("Train and save a model to see predictions here.")

with tab2:
    st.subheader("Upload a CSV with a 'text' column")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None and predictor is not None:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("CSV must have a 'text' column.")
        else:
            out = predictor.predict_dataframe(df, text_column="text", include_sentiment=use_sentiment)
            st.dataframe(out.head(100))
            risk_pct = out["risk_label"].mean() * 100
            st.metric("Share predicted at-risk", f"{risk_pct:.1f}%")
            st.download_button("Download results (CSV)", out.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")

with tab3:
    st.subheader("Visualizations")
    if predictor is None:
        st.info("Load a model and run batch predictions to see trend charts. You can also upload a CSV with predictions.")
    else:
        st.caption("Upload a CSV with 'text' (and optional 'created_at', 'platform') for charts.")
    chart_file = st.file_uploader("CSV for charts", type=["csv"], key="chart_csv")
    if chart_file is not None:
        df = pd.read_csv(chart_file)
        if "text" in df.columns and predictor is not None:
            out = predictor.predict_dataframe(df, text_column="text", include_sentiment=use_sentiment)
            col1, col2 = st.columns(2)
            with col1:
                fig = px.histogram(out, x="risk_label", nbins=2, title="Risk distribution")
                fig.update_layout(xaxis_title="Risk (0=Non-risk, 1=At-risk)")
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig2 = px.histogram(out, x="risk_prob", nbins=30, title="Distribution of P(at-risk)")
                st.plotly_chart(fig2, use_container_width=True)
            if "created_at" in out.columns:
                out["created_at"] = pd.to_datetime(out["created_at"], errors="coerce")
                out = out.dropna(subset=["created_at"])
                if not out.empty:
                    daily = out.set_index("created_at").resample("D")["risk_label"].mean()
                    fig3 = px.line(x=daily.index, y=daily.values, title="Daily at-risk rate over time")
                    fig3.update_layout(xaxis_title="Date", yaxis_title="Share at-risk")
                    st.plotly_chart(fig3, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown("**Technologies:** NLP (NLTK, TF-IDF), VADER sentiment, scikit-learn (RF/SVM/MLP)")
