
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class ManualGradientDescent(RegressorMixin, BaseEstimator):
    """Batch Gradient Descent regressor with optional L2 regularization."""

    def __init__(self, learning_rate=0.01, epochs=5000, alpha=0.0):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must contain the same non-zero number of rows.")
        if self.learning_rate <= 0 or self.epochs <= 0 or self.alpha < 0:
            raise ValueError(
                "learning_rate and epochs must be positive; alpha cannot be negative."
            )

        n_samples, n_features = X.shape

        self.weights_ = np.zeros(n_features, dtype=float)
        self.bias_ = 0.0
        self.n_features_in_ = n_features
        self.loss_history_ = []

        # A conservative step size for the squared-error objective.
        X_aug = np.column_stack([X, np.ones(n_samples)])
        lipschitz = 2.0 * (np.linalg.norm(X_aug, ord=2) ** 2) / n_samples

        self.effective_learning_rate_ = (
            min(self.learning_rate, 1.0 / lipschitz)
            if lipschitz > 0
            else self.learning_rate
        )

        # Record the initial objective before the first update.
        pred = X @ self.weights_ + self.bias_
        initial_loss = (
            np.mean((pred - y) ** 2)
            + self.alpha * np.sum(self.weights_ ** 2)
        )
        self.loss_history_.append(float(initial_loss))

        # Batch Gradient Descent training.
        for _ in range(self.epochs):
            pred = X @ self.weights_ + self.bias_
            error = pred - y

            grad_w = (
                (2.0 / n_samples) * (X.T @ error)
                + 2.0 * self.alpha * self.weights_
            )
            grad_b = (2.0 / n_samples) * np.sum(error)

            self.weights_ -= self.effective_learning_rate_ * grad_w
            self.bias_ -= self.effective_learning_rate_ * grad_b

            updated = X @ self.weights_ + self.bias_
            loss = (
                np.mean((updated - y) ** 2)
                + self.alpha * np.sum(self.weights_ ** 2)
            )
            self.loss_history_.append(float(loss))

        # Record the actual number of completed epochs.
        self.n_iter_ = self.epochs

        return self

    def predict(self, X):
        check_is_fitted(self, ["weights_", "bias_"])

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Input must have the same number of features used during fitting."
            )

        return X @ self.weights_ + self.bias_
