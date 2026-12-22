import numpy as np

from dataset.splits import read_manifest
from fers.clustering import dbscan, k_means
from fers.clustering.metrics import silhouette_score
from src.gradios.fers.browser import navigate
from src.gradios.fers.clustering_vis import analyze, build_app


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
    assert np.isclose(silhouette_score(points, labels), 1 - (1 / 10.5 + 1 / 9.5) / 2)


def test_singleton_score_is_zero():
    points = np.array([[0], [0], [10]])
    assert np.isclose(silhouette_score(points, np.array([0, 0, 1])), 2 / 3)


def test_clustering_vis_v2():
    manifest = read_manifest('outputs/data.yml')
    project, scan, label = manifest['valid'][0]
    state, *_ = navigate('outputs/database/rft_v2', project, scan, with_meta=True, split='valid')
    assert state is not None
    for ch in ('Abs1 80 Hz', 'Diff A1_A2 40 Hz'):
        for method in ('DBSCAN', 'K-Means'):
            for fspace in ('RFT Nominalized', 'Cartesian (mV)'):
                fig, summary, table = analyze(state, label, ch, method, fspace, True, 1.0, 0.5, 5, 3)
                assert fig is not None
                assert 'RFT' in summary and 'clusters' in summary
                assert table is not None and len(table['data']) == len(state[1][label])
    assert build_app() is not None
