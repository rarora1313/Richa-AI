"""Binary logistic regression trained with batch gradient descent.

Minimises mean log-loss  J(w, b) = -(1/n) Σ [ y·log(p) + (1-y)·log(1-p) ],
p = sigmoid(Xw + b). The gradient has the same shape as linear regression's —
dJ/dw = (1/n) X^T (p - y) — which is the point of deriving it by hand.
"""

import numpy as np


def _sigmoid(z):
    # clip to keep exp() finite; sigmoid saturates beyond ±35 anyway
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class LogisticRegressionGD:
    def __init__(self, learning_rate=0.5, n_iters=3000, tol=1e-10):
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
        b = 0.0
        prev_loss = np.inf
        eps = 1e-12
        for _ in range(self.n_iters):
            p = _sigmoid(Xs @ w + b)
            loss = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
            self.loss_history_.append(loss)
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
            grad = p - y
            w -= self.learning_rate * (Xs.T @ grad) / n
            b -= self.learning_rate * grad.mean()

        self.coef_ = w / self._sigma
        self.intercept_ = float(b - (w * self._mu / self._sigma).sum())
        return self

    def predict_proba(self, X):
        return _sigmoid(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y):
        """Accuracy."""
        return float(np.mean(self.predict(X) == np.asarray(y)))
