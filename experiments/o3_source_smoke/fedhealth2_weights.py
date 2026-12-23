"""FedHealth 2 equations 5–7 for the current SSM's single encoder BN layer."""
import numpy as np


def client_weights(means, variances, self_weight=0.5):
    means = np.asarray(means, dtype=np.float64)
    variances = np.asarray(variances, dtype=np.float64)
    if (means.ndim != 2 or len(means) < 2 or means.shape != variances.shape
            or means.shape[1] == 0 or not 0 <= self_weight <= 1
            or not np.isfinite(means).all() or not np.isfinite(variances).all()
            or (variances < 0).any()):
        raise ValueError('Expected finite client-by-channel BN statistics and nonnegative variances')
    features = np.concatenate([means, np.sqrt(variances)], axis=1)
    distances = np.linalg.norm(features[:, None] - features[None, :], axis=2)
    weights = np.zeros_like(distances)
    for client, row in enumerate(distances):
        others = np.arange(len(row)) != client
        identical = others & (row == 0)
        if identical.any():
            weights[client, identical] = (1-self_weight) / identical.sum()
        else:
            inverse = row[others].min() / row[others]
            weights[client, others] = (1-self_weight) * inverse / inverse.sum()
        weights[client, client] = self_weight
    return distances, weights
