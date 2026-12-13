from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import (
    compare_classical_models,
    train_linear_regression,
    train_logistic_classifier,
)

ROOT = Path(__file__).resolve().parent


def test_linear_regression_decreases_loss() -> None:
    frame = pd.read_csv(ROOT / "Student_Performance.csv")
    frame["Extracurricular Activities"] = frame["Extracurricular Activities"].map(
        {"Yes": 1, "No": 0}
    )
    x = frame.drop(columns=["Performance Index"]).values
    y = frame["Performance Index"].values
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    result = train_linear_regression(
        RegressionInput(x_train, y_train, x_test, y_test, learning_rate=0.05, epochs=200)
    )
    assert len(result.loss_history) == 200
    assert result.loss_history[-1] < result.loss_history[0]
    assert result.predictions.shape == (len(y_test),)


def test_logistic_and_baselines() -> None:
    frame = pd.read_csv(ROOT / "german.csv", sep=";")
    y = frame["Creditability"].values
    x = frame.drop(columns=["Creditability"]).values
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    data = ClassificationInput(x_train, y_train, x_test, y_test, learning_rate=0.1, epochs=300)
    own = train_logistic_classifier(data)
    assert own.probabilities.shape == (len(y_test),)
    assert set(np.unique(own.predictions)).issubset({0, 1})
    assert own.loss_history[-1] <= own.loss_history[0] + 1e-6

    baselines = compare_classical_models(data)
    assert baselines.logistic_regression.roc_auc > 0.7
    assert baselines.decision_tree.roc_auc > 0.6
    assert baselines.knn.roc_auc > 0.6


if __name__ == "__main__":
    test_linear_regression_decreases_loss()
    test_logistic_and_baselines()
    print("All tests passed")
