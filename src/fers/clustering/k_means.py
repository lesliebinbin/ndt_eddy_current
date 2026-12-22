import mlpack
import numpy as np


def cluster(features, k=3):
    points = np.ascontiguousarray(features, dtype=np.float64)
    if not 1 <= k <= len(np.unique(points, axis=0)):
        raise ValueError('K must be between 1 and the number of distinct points')
    # Keep the best of ten reproducible k-means++ starts.
    def fit(seed):
        result = mlpack.kmeans(input_=points, clusters=int(k), seed=seed,
                               labels_only=True, kmeans_plus_plus=True)
        labels = result['output'].astype(np.int64).ravel()
        residual = points - result['centroid'][labels]
        return np.sum(residual ** 2), labels

    return min((fit(seed) for seed in range(42, 52)), key=lambda run: run[0])[1]
