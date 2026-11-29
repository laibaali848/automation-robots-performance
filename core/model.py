import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class RobotModelTrainer:
    """Trains and evaluates a scikit-learn model on processed features."""

    def __init__(
        self,
        task_type: str = "classification",
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.task_type = task_type.lower()
        self.test_size = test_size
        self.random_state = random_state

        if self.task_type == "classification":
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
            )
        elif self.task_type == "regression":
            self.model = RandomForestRegressor(
                n_estimators=100,
                random_state=self.random_state,
            )
        else:
            raise ValueError("task_type must be 'classification' or 'regression'.")

    def train_and_evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        if X is None or y is None or X.empty or len(y) == 0:
            raise ValueError("Feature matrix X and target y cannot be empty.")
        if len(X) != len(y):
            raise ValueError("Feature matrix X and target y must have the same length.")
        if len(X) < 2:
            raise ValueError("At least 2 samples are required to split and train the model.")

        stratify = None
        if self.task_type == "classification" and y.nunique() > 1:
            if y.value_counts().min() >= 2:
                stratify = y

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify,
        )

        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)

        if self.task_type == "classification":
            score = float(accuracy_score(y_test, predictions))
            metrics = {
                "accuracy": round(score, 4),
                "test_samples": len(y_test),
            }
        else:
            r2 = float(r2_score(y_test, predictions))
            rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
            metrics = {
                "r2_score": round(r2, 4),
                "rmse": round(rmse, 4),
                "test_samples": len(y_test),
            }

        logger.info("Model evaluation complete (%s): %s", self.task_type, metrics)
        return {
            "metrics": metrics,
            "predictions": predictions,
            "y_test": y_test,
        }