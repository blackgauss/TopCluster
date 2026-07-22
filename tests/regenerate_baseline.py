"""
Regenerate baseline outputs.

This script runs the clustering/merge pipeline on fixed random seeds
and saves the exact outputs to .npz files.  Run this whenever the
algorithm changes and you intentionally want to update baselines.

Usage:
    .venv/bin/python tests/regenerate_baseline.py
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix


def build_knn_graph(X, k=6, metric="cosine"):
    nbrs = NearestNeighbors(n_neighbors=k, metric=metric)
    nbrs.fit(X)
    G = nbrs.kneighbors_graph(X, mode="distance")
    return G.minimum(G.T)


# ------------------------------------------------------------------
# 1. Baseline for iterative_cluster_hlabels
# ------------------------------------------------------------------
print("Regenerating hlabels baseline ...")
from topological_cluster.cluster import iterative_cluster_hlabels

np.random.seed(0)
X_hlabels = np.vstack([
    np.random.randn(15, 10) + 5 * np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
    np.random.randn(15, 10) - 5 * np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
]).astype(np.float32)

G_hlabels = build_knn_graph(X_hlabels)
labels_h = iterative_cluster_hlabels(G_hlabels, max_iter=5, num_iter=2, min_size=2)
np.savez("tests/baseline_hlabels.npz", labels=labels_h)
print(f"  stored {labels_h.shape[0]} labels, {len(np.unique(labels_h))} clusters")


# ------------------------------------------------------------------
# 2. Baseline for iterative_cluster
# ------------------------------------------------------------------
print("Regenerating cluster baseline ...")
from topological_cluster.cluster import iterative_cluster

labels_i = iterative_cluster(G_hlabels, max_iter=5, num_iter=2, min_size=2)
np.savez("tests/baseline_clusters.npz", labels=labels_i)
print(f"  stored {labels_i.shape[0]} labels, {len(np.unique(labels_i))} clusters")


# ------------------------------------------------------------------
# 3. Baseline for merge_small_clusters_by_distance
# ------------------------------------------------------------------
print("Regenerating merge baseline ...")
from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper
from topological_cluster.merge import merge_small_clusters_by_distance
from topological_cluster.merge import iterative_merge_distance_based

np.random.seed(42)
X_merge = np.random.randn(40, 5).astype(np.float32)
model_merge = TopologicalKNNClusterWrapper(
    n_neighbors=6, max_iter=3, num_iter=2, min_size=2,
)
labels_merge = model_merge.fit_predict(X_merge)

merged = merge_small_clusters_by_distance(
    labels_merge, X_merge, min_size=5, k=10,
    max_distance=0.8, metric="cosine",
)
np.savez("tests/baseline_merge.npz", labels=merged)
print(f"  stored {len(merged)} labels, {len(np.unique(merged))} clusters")


# ------------------------------------------------------------------
# 4. Baseline for iterative_merge_distance_based
# ------------------------------------------------------------------
print("Regenerating iterative_merge baseline ...")

iter_merged = iterative_merge_distance_based(
    labels_merge, X_merge, min_size=5,
    max_distance=0.8, metric="cosine", steps=5,
)
np.savez("tests/baseline_iterative_merge.npz", labels=iter_merged)
print(f"  stored {len(iter_merged)} labels, {len(np.unique(iter_merged))} clusters")

print("Done. Baseline files written to tests/baseline_*.npz")
