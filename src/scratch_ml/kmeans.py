"""K-means clustering (Lloyd's algorithm) with k-means++ initialisation.

Repeats: assign every point to its nearest centroid, move each centroid to the
mean of its points — until assignments stop changing. k-means++ seeds centroids
far apart, which is most of the practical difference between "works" and
"stuck in a bad local minimum".
"""

import numpy as np


class KMeansScratch:
    def __init__(self, n_clusters=3, n_iters=300, n_init=10, random_state=None):
        self.n_clusters = n_clusters
        self.n_iters = n_iters
        self.n_init = n_init
        self.random_state = random_state

    def _init_centroids(self, X, rng):
        """k-means++: each new centroid is sampled ∝ squared distance to the nearest chosen one."""
        centroids = [X[rng.integers(len(X))]]
        for _ in range(1, self.n_clusters):
            d2 = np.min(
                ((X[:, None, :] - np.array(centroids)[None, :, :]) ** 2).sum(-1), axis=1)
            probs = d2 / d2.sum()
            centroids.append(X[rng.choice(len(X), p=probs)])
        return np.array(centroids)

    def _run_once(self, X, rng):
        centroids = self._init_centroids(X, rng)
        labels = np.full(len(X), -1)
        for _ in range(self.n_iters):
            distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
            new_labels = distances.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(self.n_clusters):
                if (labels == k).any():
                    centroids[k] = X[labels == k].mean(axis=0)
        inertia = float(((X - centroids[labels]) ** 2).sum())
        return centroids, labels, inertia

    def fit(self, X):
        """A single Lloyd's run can stall in a local minimum, so run n_init
        times from fresh k-means++ seeds and keep the lowest-inertia result
        (the same remedy scikit-learn uses)."""
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            centroids, labels, inertia = self._run_once(X, rng)
            if best is None or inertia < best[2]:
                best = (centroids, labels, inertia)
        self.cluster_centers_, self.labels_, self.inertia_ = best
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = ((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(-1)
        return distances.argmin(axis=1)
