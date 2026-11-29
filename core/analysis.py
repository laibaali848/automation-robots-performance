import logging
import pandas as pd

logger = logging.getLogger(__name__)


class DataAnalyzer:
    """Computes summary statistics, correlations, and IQR-based outlier counts."""

    def __init__(self, df: pd.DataFrame):
        if df is None or df.empty:
            raise ValueError("Cannot analyze an empty DataFrame.")
        self.df = df.copy()

    def summary_stats(self) -> pd.DataFrame:
        """Return descriptive statistics for numeric columns."""
        num_df = self.df.select_dtypes(include="number")
        if num_df.empty:
            return pd.DataFrame()
        return num_df.describe().T

    def correlation_matrix(self) -> pd.DataFrame:
        """Return correlation matrix for numeric columns."""
        num_df = self.df.select_dtypes(include="number")
        if num_df.empty:
            return pd.DataFrame()
        return num_df.corr()

    def detect_outliers_iqr(self, multiplier: float = 1.5) -> pd.DataFrame:
        """Count outliers per numeric column using the Interquartile Range (IQR)."""
        if multiplier <= 0:
            raise ValueError("IQR multiplier must be positive.")

        num_df = self.df.select_dtypes(include="number")
        columns = ["column", "outlier_count", "lower_bound", "upper_bound"]
        rows = []

        for col in num_df.columns:
            series = num_df[col].dropna()
            if series.empty:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - multiplier * iqr
            upper = q3 + multiplier * iqr
            count = int(((series < lower) | (series > upper)).sum())

            rows.append(
                {
                    "column": col,
                    "outlier_count": count,
                    "lower_bound": round(float(lower), 4),
                    "upper_bound": round(float(upper), 4),
                }
            )

        logger.info(
            "Completed IQR outlier detection across %d numeric columns.",
            len(num_df.columns),
        )
        return pd.DataFrame(rows, columns=columns)   