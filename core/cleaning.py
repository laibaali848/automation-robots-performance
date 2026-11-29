import logging
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class BaseProcessor:
    """Base class for dataset processing steps."""

    def __init__(self, df: pd.DataFrame):
        if df is None or df.empty:
            raise ValueError("Input DataFrame cannot be empty.")
        self.df = df.copy()


class DataCleaner(BaseProcessor):
    """Handles duplicates, missing values, type conversion, encoding, and scaling."""

    def __init__(self, df: pd.DataFrame):
        super().__init__(df)
        self.scaler = StandardScaler()
        self.report = {}

    def remove_duplicates(self) -> "DataCleaner":
        before = len(self.df)
        self.df = self.df.drop_duplicates().reset_index(drop=True)
        removed = before - len(self.df)
        self.report["duplicates_removed"] = removed
        logger.info("Removed %d duplicate rows.", removed)
        return self

    def convert_types(self) -> "DataCleaner":
        for col in self.df.columns:
            if self.df[col].dtype == "object":
                converted = pd.to_numeric(self.df[col], errors="coerce")
                # Convert only if at least half of non-null values parse as numeric
                non_null = self.df[col].notna().sum()
                if non_null > 0 and converted.notna().sum() / non_null >= 0.5:
                    self.df[col] = converted
        return self

    def handle_missing_values(self) -> "DataCleaner":
        missing_before = int(self.df.isna().sum().sum())
        num_cols = self.df.select_dtypes(include="number").columns
        cat_cols = self.df.select_dtypes(exclude="number").columns

        for col in num_cols:
            if self.df[col].isna().any():
                median_val = self.df[col].median()
                fill_val = median_val if pd.notna(median_val) else 0.0
                self.df[col] = self.df[col].fillna(fill_val)

        for col in cat_cols:
            if self.df[col].isna().any():
                mode_val = self.df[col].mode()
                fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
                self.df[col] = self.df[col].fillna(fill_val)

        self.report["missing_values_filled"] = missing_before
        logger.info("Filled %d missing values.", missing_before)
        return self

    def clean_basic(self) -> pd.DataFrame:
        """Run duplicate removal, type conversion, and missing value imputation."""
        self.remove_duplicates().convert_types().handle_missing_values()
        return self.df

    def encode_and_scale(self, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
        """Encode categorical features and scale numeric features (excluding target)."""
        if target_col not in self.df.columns:
            raise ValueError(f"Target column '{target_col}' not found.")

        y = self.df[target_col]
        X = self.df.drop(columns=[target_col])

        # Drop obvious ID columns without accidentally dropping unrelated features containing 'id'
        id_cols = [
            c for c in X.columns
            if c.lower() == "id"
            or c.lower().endswith("_id")
            or c.lower().startswith("id_")
        ]
        if id_cols:
            X = X.drop(columns=id_cols)

        cat_cols = X.select_dtypes(exclude="number").columns.tolist()
        X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)

        num_cols = X_encoded.select_dtypes(include="number").columns.tolist()
        if num_cols:
            X_encoded[num_cols] = self.scaler.fit_transform(X_encoded[num_cols])

        return X_encoded, y