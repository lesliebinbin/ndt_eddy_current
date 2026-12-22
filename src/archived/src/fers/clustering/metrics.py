import numpy as np


def silhouette_score(points, labels):
    """Mean Euclidean silhouette for assigned frames; singleton scores are zero."""
    groups, counts = np.unique(labels, return_counts=True)
    if not 1 < len(groups) < len(points):
        raise ValueError('Expected between 2 and N-1 clusters')
    scores = np.zeros(len(points))
    for start in range(0, len(points), 128):
        block = slice(start, start + 128)
        distances = np.linalg.norm(points[block, None] - points, axis=2)
        means = np.column_stack([distances[:, labels == g].mean(axis=1) for g in groups])
        own = np.searchsorted(groups, labels[block])
        idx = (np.arange(len(own)), own)
        size = counts[own]
        a = means[idx] * size / np.maximum(size - 1, 1)
        means[idx] = np.inf
        b = means.min(axis=1)
        denom = np.maximum(a, b)
        np.divide(b - a, denom, out=scores[block], where=(size > 1) & (denom > 0))
    return scores.mean()
