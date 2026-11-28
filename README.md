# Automation Robots Performance

An interactive Streamlit application and modular Python backend for loading, cleaning, analyzing, visualizing, and modeling industrial automation robot performance data. It brings together data preprocessing, statistical and outlier analysis, Random Forest modeling, and interactive charts in a single workflow.

## Project Structure

- `app.py`: Streamlit interface with interactive controls, four Matplotlib charts (bar, line, histogram, scatter), and cleaned data download.
- `core/loader.py`: `load_robot_data` function for CSV validation and loading.
- `core/cleaning.py`: `BaseProcessor` and `DataCleaner` (inheriting from `BaseProcessor` and using `StandardScaler` composition) for deduplication, missing-value handling, type conversion, encoding, and scaling.
- `core/analysis.py`: `DataAnalyzer` for summary statistics, correlation matrices, and IQR outlier detection.
- `core/model.py`: `RobotModelTrainer` for classification (`RandomForestClassifier`) and regression (`RandomForestRegressor`) training and evaluation.
- `core/pipeline.py`: `RobotPerformancePipeline` orchestrating loading, cleaning, analysis, and model evaluation.
- `tests/test_pipeline.py`: `pytest` unit tests for cleaning, analysis, loading validation, and pipeline execution.
- `reports/`: Saved screenshots and report assets.

## Setup

```bash
pip install -r requirements.txt
```

## Usage
```bash
streamlit run app.py
```

### Run Unit Tests
```bash
python -m pytest -v
```

## AI & Source Declaration

- **AI Assistance:** AI tools were used during development and debugging to help structure code, review logic, and prepare documentation. All code, tests, and outputs were inspected, tested, and verified locally.
- **Libraries & Sources:** Built with Python, `streamlit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and `pytest`.
