import logging
import pandas as pd

from core.analysis import DataAnalyzer
from core.cleaning import DataCleaner
from core.loader import load_robot_data
from core.model import RobotModelTrainer

logger = logging.getLogger(__name__)


class RobotPerformancePipeline:
    """Orchestrates data loading, cleaning, exploratory analysis, and model training."""

    def __init__(self, file_source, target_col: str, task_type: str = "classification"):
        self.file_source = file_source
        self.target_col = target_col
        self.task_type = task_type
        self.raw_df: pd.DataFrame | None = None
        self.cleaned_df: pd.DataFrame | None = None
        self.cleaner: DataCleaner | None = None

    def run_data_and_analysis(self) -> dict:
        self.raw_df = load_robot_data(self.file_source)
        self.cleaner = DataCleaner(self.raw_df)
        self.cleaned_df = self.cleaner.clean_basic()

        analyzer = DataAnalyzer(self.cleaned_df)
        return {
            "raw_shape": self.raw_df.shape,
            "cleaned_shape": self.cleaned_df.shape,
            "cleaning_report": self.cleaner.report,
            "summary_stats": analyzer.summary_stats(),
            "correlation_matrix": analyzer.correlation_matrix(),
            "outliers": analyzer.detect_outliers_iqr(),
        }

    def run_model(self) -> dict:
        if self.cleaned_df is None or self.cleaner is None:
            self.run_data_and_analysis()

        X, y = self.cleaner.encode_and_scale(target_col=self.target_col)
        trainer = RobotModelTrainer(task_type=self.task_type)
        return trainer.train_and_evaluate(X, y)