from pathlib import Path
import pandas as pd
import pytest

from core.cleaning import DataCleaner
from core.loader import load_robot_data
from core.pipeline import RobotPerformancePipeline


def test_cleaner_removes_duplicates_and_handles_missing():
    df = pd.DataFrame({
        "Robot_ID": ["R1", "R1", "R2"],
        "Robot_Type": ["Welder", "Welder", None],
        "Speed": [10.0, 10.0, None],
        "Target": [0, 0, 1],
    })
    cleaner = DataCleaner(df)
    cleaned = cleaner.clean_basic()

    assert len(cleaned) == 2
    assert cleaned.isna().sum().sum() == 0


def test_loader_rejects_missing_file():
    with pytest.raises(FileNotFoundError):
        load_robot_data("data/does_not_exist.csv")


def test_full_pipeline_if_dataset_present():
    csv_path = Path("data/automation_robots_performance.csv")
    if not csv_path.exists():
        pytest.skip("Dataset CSV not present in data/")

    pipeline = RobotPerformancePipeline(
        file_source=csv_path,
        target_col="Maintenance_Required",
        task_type="classification",
    )
    results = pipeline.run_data_and_analysis()
    assert results["cleaned_shape"][0] > 0