import mlpack
import numpy as np


def cluster(features, eps=0.3, min_samples=5):
    points = np.ascontiguousarray(features, dtype=np.float64)
    if len(points) < min_samples:
        return np.full(len(points), -1, dtype=np.int64)
    result = mlpack.dbscan(input_=points, epsilon=float(eps), min_size=int(min_samples))
    return result['assignments'].astype(np.int64).ravel()
