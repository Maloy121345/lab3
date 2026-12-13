from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationInput,
    ClassificationMetrics,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
)


def _as_2d(array) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    return values


def _as_1d(array) -> np.ndarray:
    return np.asarray(array, dtype=float).reshape(-1)


def _standardize_train_test(
    train_features: np.ndarray, test_features: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (train_features - mean) / std, (test_features - mean) / std, mean, std


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    x_train = _as_2d(data.train_features)
    y_train = _as_1d(data.train_target)
    x_test = _as_2d(data.test_features)

    x_train_scaled, x_test_scaled, _, _ = _standardize_train_test(x_train, x_test)

    n_samples, n_features = x_train_scaled.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0
    loss_history: list[float] = []

    for _ in range(data.epochs):
        predictions = x_train_scaled @ weights + bias
        errors = predictions - y_train
        mse = float(np.mean(errors**2))
        loss_history.append(mse)

        grad_w = (2.0 / n_samples) * (x_train_scaled.T @ errors)
        grad_b = (2.0 / n_samples) * float(np.sum(errors))
        weights = weights - data.learning_rate * grad_w
        bias = bias - data.learning_rate * grad_b

    test_predictions = x_test_scaled @ weights + bias
    return RegressionResult(
        weights=weights,
        bias=float(bias),
        loss_history=loss_history,
        predictions=test_predictions,
    )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    x_train = _as_2d(data.train_features)
    y_train = _as_1d(data.train_target)
    x_test = _as_2d(data.test_features)

    x_train_scaled, x_test_scaled, _, _ = _standardize_train_test(x_train, x_test)

    n_samples, n_features = x_train_scaled.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0
    loss_history: list[float] = []
    eps = 1e-12

    for _ in range(data.epochs):
        logits = x_train_scaled @ weights + bias
        probabilities = _sigmoid(logits)
        loss = float(
            -np.mean(
                y_train * np.log(probabilities + eps)
                + (1.0 - y_train) * np.log(1.0 - probabilities + eps)
            )
        )
        loss_history.append(loss)

        errors = probabilities - y_train
        grad_w = (x_train_scaled.T @ errors) / n_samples
        grad_b = float(np.sum(errors) / n_samples)
        weights = weights - data.learning_rate * grad_w
        bias = bias - data.learning_rate * grad_b

    test_probabilities = _sigmoid(x_test_scaled @ weights + bias)
    test_predictions = (test_probabilities >= 0.5).astype(int)
    return ClassificationResult(
        weights=weights,
        bias=float(bias),
        loss_history=loss_history,
        probabilities=test_probabilities,
        predictions=test_predictions,
    )


def _classification_metrics(y_true, y_pred, y_proba) -> ClassificationMetrics:
    return ClassificationMetrics(
        roc_auc=float(roc_auc_score(y_true, y_proba)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
    )


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    x_train = _as_2d(data.train_features)
    y_train = _as_1d(data.train_target).astype(int)
    x_test = _as_2d(data.test_features)
    y_test = _as_1d(data.test_target).astype(int)

    x_train_scaled, x_test_scaled, _, _ = _standardize_train_test(x_train, x_test)

    logistic = LogisticRegression(max_iter=2000, random_state=42)
    logistic.fit(x_train_scaled, y_train)
    logistic_proba = logistic.predict_proba(x_test_scaled)[:, 1]
    logistic_pred = logistic.predict(x_test_scaled)

    tree = DecisionTreeClassifier(max_depth=6, random_state=42)
    tree.fit(x_train, y_train)
    tree_proba = tree.predict_proba(x_test)[:, 1]
    tree_pred = tree.predict(x_test)

    knn = KNeighborsClassifier(n_neighbors=15)
    knn.fit(x_train_scaled, y_train)
    knn_proba = knn.predict_proba(x_test_scaled)[:, 1]
    knn_pred = knn.predict(x_test_scaled)

    return BaselineComparisonResult(
        logistic_regression=_classification_metrics(y_test, logistic_pred, logistic_proba),
        decision_tree=_classification_metrics(y_test, tree_pred, tree_proba),
        knn=_classification_metrics(y_test, knn_pred, knn_proba),
    )
