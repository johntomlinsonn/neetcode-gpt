import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        n = len(y_true)
        tot = 0
        for i in range(n):
            true = int(y_true[i])
            pred = np.clip(y_pred[i], 1e-7, 1 - 1e-7)
            tot += true * np.log(pred) + (1 - true) * np.log(1 - pred)
        return np.round(-(tot / n), 4)

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        n = len(y_true)
        tot = 0
        for i in range(n):
            one_d_n = len(y_true[i])
            for j in range(one_d_n):
                true = int(y_true[i][j])
                pred = np.clip(y_pred[i][j], 1e-7, 1 - 1e-7)
                tot += true * np.log(pred)
        return np.round(-tot / n, 4)
