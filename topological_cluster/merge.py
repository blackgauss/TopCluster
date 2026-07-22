from sklearn.neighbors import NearestNeighbors
import numpy as np


def merge_small_clusters_by_distance(
    labels, X, min_size=50, k=5, max_distance=0.5, metric="euclidean"
):
    """
    Merge small clusters to nearby large clusters based on distance threshold.

    For each point in a small cluster (< min_size), find the k-nearest neighbors
    from large clusters (>= min_size). If the closest large cluster neighbor is
    within max_distance, merge the point to that cluster. Otherwise, label as noise (-1).

    Parameters:
    -----------
    labels : array-like
        Cluster labels for each point
    X : array-like
        Feature matrix of shape (n_samples, n_features)
    min_size : int
        Minimum cluster size to be considered stable
    k : int
        Number of nearest neighbors to consider
    max_distance : float
        Maximum distance threshold for merging
    metric : str
        Distance metric for nearest neighbors

    Returns:
    --------
    new_labels : numpy.ndarray
        Updated cluster labels
    """
    labels = np.asarray(labels).copy()
    n_samples = len(labels)

    if n_samples == 0:
        return labels

    # Identify large and small clusters
    unique_labels, counts = np.unique(labels, return_counts=True)
    large_cluster_labels = set(unique_labels[counts >= min_size])

    if len(large_cluster_labels) == 0:
        # No large clusters, mark everything as noise
        noise_label = "-1" if labels.dtype.kind in ('U', 'O') else -1
        return np.full(n_samples, noise_label, dtype=labels.dtype)

    # Get indices of points in large vs small clusters
    large_cluster_mask = np.isin(labels, [str(x) if isinstance(x, str) else x for x in large_cluster_labels])
    small_cluster_mask = ~large_cluster_mask

    large_indices = np.where(large_cluster_mask)[0]
    small_indices = np.where(small_cluster_mask)[0]

    if len(small_indices) == 0:
        # No small clusters to merge
        return labels

    if len(large_indices) == 0:
        # No large clusters to merge to
        noise_label = "-1" if labels.dtype.kind in ('U', 'O') else -1
        labels[small_indices] = noise_label
        return labels

    # Build k-NN index on large cluster points only
    k_effective = min(k, len(large_indices))
    nn = NearestNeighbors(n_neighbors=k_effective, metric=metric)
    nn.fit(X[large_indices])

    # Find nearest large cluster points for each small cluster point
    distances, neighbor_indices_rel = nn.kneighbors(X[small_indices])

    # Convert relative indices back to global indices
    neighbor_indices_global = large_indices[neighbor_indices_rel]

    # Process each small cluster point
    new_labels = labels.copy()
    noise_label = "-1" if labels.dtype.kind in ('U', 'O') else -1

    for i, small_idx in enumerate(small_indices):
        # Get the closest large cluster neighbor
        closest_distance = distances[i, 0]
        closest_neighbor_idx = neighbor_indices_global[i, 0]
        closest_cluster_label = labels[closest_neighbor_idx]

        # Merge if within distance threshold
        if closest_distance <= max_distance:
            new_labels[small_idx] = closest_cluster_label
        else:
            new_labels[small_idx] = noise_label
    return new_labels


def iterative_merge_distance_based(
    labels, X, min_size=50, max_distance=0.5, metric="euclidean", steps=10
):
    """
    Iteratively merge small clusters to nearby large clusters based on distance threshold.

    Recursively applies merge_small_clusters_by_distance.

    Parameters:
    -----------
    labels : array-like
        Initial cluster labels for each point
    X : array-like
        Feature matrix of shape (n_samples, n_features)
    min_size : int
        Minimum cluster size to be considered stable
    k : int
        Number of nearest neighbors to consider
    max_distance : float
        Maximum distance threshold for merging
    metric : str
        Distance metric for nearest neighbors
    max_iter : int
        Maximum number of iterations to perform
    """
    # Create a copy of the initial labels and convert to strings to handle mixed types
    current_labels = np.asarray([str(label) for label in labels])

    for iteration in range(1, min_size + steps, steps):
        min_size_iter = iteration + 1  # Increment min_size each iteration
        new_labels = merge_small_clusters_by_distance(
            current_labels, X, min_size_iter, 2 * min_size_iter, max_distance, metric
        )

        # Check for convergence (no changes in labels)
        # if np.array_equal(new_labels, current_labels):
        #    print(f"Converged after {iteration} iterations.")
        #    break

        current_labels = new_labels
    return current_labels
