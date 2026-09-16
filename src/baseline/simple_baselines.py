import numpy as np


def persistence_forecast(X: np.ndarray) -> np.ndarray:
    return X[:, -1]


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))
