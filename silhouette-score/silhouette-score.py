import numpy as np


def silhouette_score(X: list, labels: list[int]) -> float:
    """
    Returns the mean Silhouette Score as a Python float.
    """
    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels)

    n_samples = X_arr.shape[0]
    if n_samples <= 1:
        return 0.0

    unique_labels = np.unique(labels_arr)
    if len(unique_labels) <= 1 or len(unique_labels) >= n_samples:
        return 0.0

    # Pairwise Euclidean distance matrix: shape (n_samples, n_samples)
    diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diff, axis=-1)

    scores = np.zeros(n_samples, dtype=float)
    cluster_masks = {lbl: (labels_arr == lbl) for lbl in unique_labels}

    for i in range(n_samples):
        own_label = labels_arr[i]
        own_mask = cluster_masks[own_label]
        own_size = np.sum(own_mask)

        # Singleton cluster convention: silhouette score is 0
        if own_size <= 1:
            scores[i] = 0.0
            continue

        # Mean intra-cluster distance a(i), excluding sample i itself
        a_i = np.sum(dist_matrix[i, own_mask]) / (own_size - 1)

        # Mean nearest-cluster distance b(i) across other clusters
        b_i = np.inf
        for other_label, other_mask in cluster_masks.items():
            if other_label == own_label:
                continue
            mean_dist = np.mean(dist_matrix[i, other_mask])
            if mean_dist < b_i:
                b_i = mean_dist

        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0.0 else 0.0

    return float(np.mean(scores))