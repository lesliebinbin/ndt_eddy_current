import numpy as np

from fers.clustering import dbscan, k_means
from fers.clustering.metrics import silhouette_score


def test_dbscan_noise():
    points = np.array([[0], [1], [10], [11], [30]])
    labels = dbscan.cluster(points, eps=1.1, min_samples=2)
    assert labels.shape == (5,)
    assert labels[0] == labels[1] != labels[2] == labels[3]
    assert labels[4] == -1


def test_kmeans_and_silhouette():
    points = np.array([[0], [1], [10], [11]])
    labels = k_means.cluster(points, 2)
    assert labels.shape == (4,)
    assert labels[0] == labels[1] != labels[2] == labels[3]
    np.testing.assert_array_equal(labels, k_means.cluster(points, 2))
    assert np.isclose(silhouette_score(points, labels), 1 - (1/10.5 + 1/9.5)/2)


def test_singleton_score_is_zero():
    points = np.array([[0], [0], [10]])
    assert np.isclose(silhouette_score(points, np.array([0, 0, 1])), 2/3)
