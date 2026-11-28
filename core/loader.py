import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


def load_robot_data(file_source) -> pd.DataFrame:
    """Load CSV data from a file path or uploaded object."""
    if file_source is None:
        raise ValueError("No dataset file provided.")

    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() != ".csv":
            raise ValueError("Only .csv files are supported.")
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(file_source)

    if df.empty:
        raise ValueError("Dataset is empty.")

    logger.info("Loaded %d rows and %d columns.", df.shape[0], df.shape[1])
    return df