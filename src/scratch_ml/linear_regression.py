"""Linear regression trained with batch gradient descent.

Minimises mean squared error  J(w, b) = (1/n) * ||Xw + b - y||^2
via the gradients  dJ/dw = (2/n) X^T (Xw + b - y),  dJ/db = (2/n) Σ(Xw + b - y).

Features are standardised internally so one learning rate works across scales;
weights are transformed back so `coef_`/`intercept_` are in original units.
"""

import numpy as np


class LinearRegressionGD:
    def __init__(self, learning_rate=0.1, n_iters=2000, tol=1e-10):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol
        self.loss_history_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape

        self._mu = X.mean(axis=0)
        self._sigma = X.std(axis=0)
        self._sigma[self._sigma == 0] = 1.0
        Xs = (X - self._mu) / self._sigma

        w = np.zeros(d)
        b = y.mean()
        prev_loss = np.inf
        for _ in range(self.n_iters):
            residual = Xs @ w + b - y
            loss = float(np.mean(residual ** 2))
            self.loss_history_.append(loss)
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
            w -= self.learning_rate * (2 / n) * (Xs.T @ residual)
            b -= self.learning_rate * (2 / n) * residual.sum()

        # undo the standardisation: y = (w/sigma)·x + (b - w·mu/sigma)
        self.coef_ = w / self._sigma
        self.intercept_ = float(b - (w * self._mu / self._sigma).sum())
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def score(self, X, y):
        """R^2, matching scikit-learn's definition."""
        y = np.asarray(y, dtype=float)
        residual = y - self.predict(X)
        return 1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum()
