from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core.loader import load_robot_data
from core.pipeline import RobotPerformancePipeline

st.set_page_config(page_title="Automation Robots Performance", layout="wide")
st.title("Automation Robots Performance Explorer")
st.write(
    "Load robot performance data, clean and analyze metrics, and run a Scikit-learn model."
)

default_path = Path("data/automation_robots_performance.csv")
uploaded_file = st.file_uploader("Upload a CSV dataset", type=["csv"])

data_source = (
    uploaded_file
    if uploaded_file is not None
    else (default_path if default_path.exists() else None)
)

if data_source is None:
    st.warning(
        "No dataset found. Place `automation_robots_performance.csv` in `data/` or upload a CSV file."
    )
    st.stop()

try:
    preview_df = load_robot_data(data_source)
except Exception as exc:
    st.error(f"Error loading dataset: {exc}")
    st.stop()

st.subheader("Data Preview")
st.dataframe(preview_df.head(15), use_container_width=True)

columns = preview_df.columns.tolist()
default_target_idx = (
    columns.index("Maintenance_Required")
    if "Maintenance_Required" in columns
    else (
        columns.index("Maintenance Required")
        if "Maintenance Required" in columns
        else max(len(columns) - 1, 0)
    )
)

col1, col2 = st.columns(2)
with col1:
    target_col = st.selectbox(
        "Select Target Column", options=columns, index=default_target_idx
    )
with col2:
    task_type = st.selectbox(
        "Select Task Type", options=["classification", "regression"], index=0
    )

if st.button("Run Cleaning, Analysis & Model"):
    try:
        if hasattr(data_source, "seek"):
            data_source.seek(0)

        pipeline = RobotPerformancePipeline(
            file_source=data_source,
            target_col=target_col,
            task_type=task_type,
        )
        summary = pipeline.run_data_and_analysis()
        model_result = pipeline.run_model()

        st.session_state["pipeline_summary"] = summary
        st.session_state["pipeline_model_result"] = model_result
        st.session_state["pipeline_cleaned_df"] = pipeline.cleaned_df
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")

if "pipeline_summary" in st.session_state and "pipeline_model_result" in st.session_state:
    summary = st.session_state["pipeline_summary"]
    model_result = st.session_state["pipeline_model_result"]
    cleaned_df = st.session_state.get("pipeline_cleaned_df")

    chart_df = (
        cleaned_df
        if isinstance(cleaned_df, pd.DataFrame) and not cleaned_df.empty
        else preview_df
    )
    numeric_cols = chart_df.select_dtypes(include="number").columns.tolist()

    st.subheader("Cleaning & Shape Summary")
    st.write(
        f"**Raw shape:** {summary['raw_shape']} | **Cleaned shape:** {summary['cleaned_shape']}"
    )
    st.json(summary["cleaning_report"])

    st.subheader("Summary Statistics")
    st.dataframe(summary["summary_stats"], use_container_width=True)

    st.subheader("Visualizations (Matplotlib)")

    # 1. Bar Chart: IQR Outlier Counts
    if not summary["outliers"].empty and {
        "column",
        "outlier_count",
    }.issubset(summary["outliers"].columns):
        fig_bar, ax_bar = plt.subplots(figsize=(8, 4))
        ax_bar.bar(
            summary["outliers"]["column"].astype(str),
            summary["outliers"]["outlier_count"],
            label="IQR Outlier Count",
        )
        ax_bar.set_title("IQR Outlier Count by Feature")
        ax_bar.set_xlabel("Numeric Feature")
        ax_bar.set_ylabel("Outlier Count")
        ax_bar.tick_params(axis="x", rotation=35)
        ax_bar.legend()
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    # 2. Line Chart: Quantile Profile across Features
    stats_df = summary["summary_stats"]
    quantile_cols = [c for c in ["min", "25%", "50%", "75%", "max"] if c in stats_df.columns]
    if not stats_df.empty and quantile_cols:
        fig_line, ax_line = plt.subplots(figsize=(8, 4))
        for q_col in quantile_cols:
            ax_line.plot(
                stats_df.index.astype(str),
                stats_df[q_col],
                marker="o",
                label=q_col,
            )
        ax_line.set_title("Feature Distribution Quantiles Across Columns")
        ax_line.set_xlabel("Numeric Feature")
        ax_line.set_ylabel("Metric Value")
        ax_line.tick_params(axis="x", rotation=35)
        ax_line.legend(title="Statistic")
        plt.tight_layout()
        st.pyplot(fig_line)
        plt.close(fig_line)

    # 3. Histogram: Single Numeric Column Distribution
    if numeric_cols:
        hist_col = st.selectbox(
            "Select column for Histogram",
            options=numeric_cols,
            key="hist_col_select",
        )
        fig_hist, ax_hist = plt.subplots(figsize=(8, 4))
        ax_hist.hist(
            chart_df[hist_col].dropna(),
            bins=25,
            label=f"{hist_col} Frequency",
        )
        ax_hist.set_title(f"Histogram of {hist_col}")
        ax_hist.set_xlabel(hist_col)
        ax_hist.set_ylabel("Frequency")
        ax_hist.legend()
        plt.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    # 4. Scatter Plot: Two Numeric Columns Relationship
    if len(numeric_cols) >= 2:
        sc_col1, sc_col2 = st.columns(2)
        with sc_col1:
            x_col = st.selectbox(
                "Select X-Axis for Scatter Plot",
                options=numeric_cols,
                index=0,
                key="scatter_x_select",
            )
        with sc_col2:
            default_y_idx = 1 if len(numeric_cols) > 1 else 0
            y_col = st.selectbox(
                "Select Y-Axis for Scatter Plot",
                options=numeric_cols,
                index=default_y_idx,
                key="scatter_y_select",
            )

        fig_scat, ax_scat = plt.subplots(figsize=(8, 4))
        ax_scat.scatter(
            chart_df[x_col],
            chart_df[y_col],
            alpha=0.5,
            label=f"{y_col} vs {x_col}",
        )
        ax_scat.set_title(f"Scatter Plot: {y_col} vs {x_col}")
        ax_scat.set_xlabel(x_col)
        ax_scat.set_ylabel(y_col)
        ax_scat.legend()
        plt.tight_layout()
        st.pyplot(fig_scat)
        plt.close(fig_scat)

    st.subheader("IQR Outlier Detection")
    st.dataframe(summary["outliers"], use_container_width=True)

    st.subheader("Correlation Matrix")
    st.dataframe(summary["correlation_matrix"], use_container_width=True)

    st.subheader("Model Evaluation Metrics")
    st.json(model_result["metrics"])

    st.subheader("Download Results")
    if isinstance(cleaned_df, pd.DataFrame) and not cleaned_df.empty:
        st.download_button(
            label="Download Cleaned Dataset (CSV)",
            data=cleaned_df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_robot_performance.csv",
            mime="text/csv",
        )
    else:
        st.download_button(
            label="Download Summary Statistics (CSV)",
            data=summary["summary_stats"].to_csv().encode("utf-8"),
            file_name="robot_summary_stats.csv",
            mime="text/csv",
        )