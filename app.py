from pathlib import Path
import pandas as pd
import streamlit as st

from core.loader import load_robot_data
from core.pipeline import RobotPerformancePipeline

st.set_page_config(page_title="Automation Robots Performance", layout="wide")
st.title("Automation Robots Performance Explorer")
st.write("Load robot performance data, clean and analyze metrics, and run a Scikit-learn model.")

default_path = Path("data/automation_robots_performance.csv")
uploaded_file = st.file_uploader("Upload a CSV dataset", type=["csv"])

data_source = uploaded_file if uploaded_file is not None else (default_path if default_path.exists() else None)

if data_source is None:
    st.warning("No dataset found. Place `automation_robots_performance.csv` in `data/` or upload a CSV file.")
    st.stop()

try:
    preview_df = load_robot_data(data_source)
except Exception as exc:
    st.error(f"Error loading dataset: {exc}")
    st.stop()

st.subheader("Data Preview")
st.dataframe(preview_df.head(15), use_container_width=True)

columns = preview_df.columns.tolist()
default_target_idx = columns.index("Maintenance_Required") if "Maintenance_Required" in columns else len(columns) - 1

col1, col2 = st.columns(2)
with col1:
    target_col = st.selectbox("Select Target Column", options=columns, index=default_target_idx)
with col2:
    task_type = st.selectbox("Select Task Type", options=["classification", "regression"], index=0)

if st.button("Run Cleaning, Analysis & Model"):
    try:
        # Reset file pointer if user uploaded a file
        if hasattr(data_source, "seek"):
            data_source.seek(0)

        pipeline = RobotPerformancePipeline(
            file_source=data_source,
            target_col=target_col,
            task_type=task_type,
        )
        summary = pipeline.run_data_and_analysis()
        model_result = pipeline.run_model()

        st.subheader("Cleaning & Shape Summary")
        st.write(f"**Raw shape:** {summary['raw_shape']} | **Cleaned shape:** {summary['cleaned_shape']}")
        st.json(summary["cleaning_report"])

        st.subheader("Summary Statistics")
        st.dataframe(summary["summary_stats"], use_container_width=True)

        st.subheader("IQR Outlier Detection")
        st.dataframe(summary["outliers"], use_container_width=True)

        st.subheader("Correlation Matrix")
        st.dataframe(summary["correlation_matrix"], use_container_width=True)

        st.subheader("Model Evaluation Metrics")
        st.json(model_result["metrics"])
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")