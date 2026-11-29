import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.analysis import DataAnalyzer
from core.cleaning import DataCleaner
from core.loader import load_robot_data
from core.pipeline import RobotPerformancePipeline


def test_cleaner_removes_duplicates_and_handles_missing():
    df = pd.DataFrame(
        {
            "Robot_ID": ["R1", "R1", "R2"],
            "Robot_Type": ["Welder", "Welder", None],
            "Speed": [10.0, 10.0, None],
            "Target": [0, 0, 1],
        }
    )

    cleaner = DataCleaner(df)
    cleaned = cleaner.clean_basic()

    assert len(cleaned) == 2
    assert int(cleaned.isna().sum().sum()) == 0


def test_analyzer_computes_stats_correlation_and_outliers():
    df = pd.DataFrame(
        {
            "Speed": [10.0, 12.0, 11.0, 13.0, 10.5, 200.0],
            "Temperature": [40.0, 42.0, 41.0, 43.0, 40.5, 42.0],
        }
    )

    analyzer = DataAnalyzer(df)
    stats = analyzer.summary_stats()
    corr = analyzer.correlation_matrix()
    outliers = analyzer.detect_outliers_iqr()

    assert not stats.empty
    assert "Speed" in stats.index
    assert not corr.empty
    assert not outliers.empty

    speed_row = outliers.loc[outliers["column"] == "Speed"].iloc[0]
    assert int(speed_row["outlier_count"]) == 1


def test_loader_rejects_missing_and_non_csv_files(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_robot_data(ROOT_DIR / "data" / "does_not_exist.csv")

    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="Only .csv files"):
        load_robot_data(txt_file)


def test_full_pipeline_if_dataset_present():
    csv_path = ROOT_DIR / "data" / "automation_robots_performance.csv"
    if not csv_path.exists():
        pytest.skip("Dataset CSV not present in data/")

    pipeline = RobotPerformancePipeline(
        file_source=csv_path,
        target_col="Maintenance Required",
        task_type="classification",
    )

    results = pipeline.run_data_and_analysis()
    model_results = pipeline.run_model()

    assert results["cleaned_shape"][0] > 0
    assert "metrics" in model_results
    assert "accuracy" in model_results["metrics"]
    assert len(model_results["predictions"]) == len(model_results["y_test"])