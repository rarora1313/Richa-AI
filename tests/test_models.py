"""Each scratch model is validated against its scikit-learn equivalent."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scratch_ml import KMeansScratch, LinearRegressionGD, LogisticRegressionGD


def test_linear_regression_matches_sklearn():
    X, y = make_regression(n_samples=400, n_features=5, noise=8.0, random_state=0)
    ours = LinearRegressionGD(n_iters=5000).fit(X, y)
    ref = LinearRegression().fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_, atol=0.05)
    assert ours.intercept_ == pytest.approx(ref.intercept_, abs=0.05)
    assert ours.score(X, y) == pytest.approx(ref.score(X, y), abs=1e-4)


def test_linear_regression_loss_decreases():
    X, y = make_regression(n_samples=200, n_features=3, noise=5.0, random_state=1)
    model = LinearRegressionGD().fit(X, y)
    losses = model.loss_history_
    assert losses[-1] < losses[0]
    assert all(b <= a + 1e-9 for a, b in zip(losses, losses[1:]))


def test_logistic_regression_close_to_sklearn():
    X, y = make_classification(n_samples=600, n_features=6, n_informative=4,
                               random_state=0)
    ours = LogisticRegressionGD(n_iters=6000).fit(X, y)
    ref = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)  # ~unregularised
    assert ours.score(X, y) == pytest.approx(ref.score(X, y), abs=0.02)
    # same decisions, not just similar accuracy
    assert np.mean(ours.predict(X) == ref.predict(X)) > 0.98


def test_kmeans_recovers_separated_blobs():
    X, y = make_blobs(n_samples=500, centers=4, cluster_std=0.6, random_state=0)
    ours = KMeansScratch(n_clusters=4, random_state=0).fit(X)
    assert adjusted_rand_score(y, ours.labels_) > 0.95


def test_kmeans_matches_sklearn_on_overlapping_blobs():
    # with cluster_std=1.0 two blobs overlap, so neither implementation can
    # recover the generating labels — but both should find the same optimum
    X, y = make_blobs(n_samples=500, centers=4, cluster_std=1.0, random_state=0)
    ours = KMeansScratch(n_clusters=4, random_state=0).fit(X)
    ref = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    assert adjusted_rand_score(ours.labels_, ref.labels_) > 0.99
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=0.01)


def test_kmeans_predict_consistent_with_fit():
    X, _ = make_blobs(n_samples=300, centers=3, random_state=2)
    model = KMeansScratch(n_clusters=3, random_state=2).fit(X)
    assert np.array_equal(model.predict(X), model.labels_)
