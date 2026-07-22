"""
Baseline tests: deterministic output on fixed inputs.

These test *behavioral* equivalence — the exact labels produced by the
algorithm should stay constant across refactors.  Run these after any
change to cluster.py or merge.py.

Usage:
    .venv/bin/python -m pytest tests/test_baseline.py -v

To regenerate:
    .venv/bin/python tests/regenerate_baseline.py
"""

import numpy as np
import pytest


# The data fixture used for all baseline tests
@pytest.fixture(scope="session")
def tiny_dataset():
    """Deterministic small dataset for regression checks."""
    np.random.seed(0)
    # Two well-separated clusters of 15 points each in 10-D
    p1 = np.random.randn(15, 10) + 5 * np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p2 = np.random.randn(15, 10) - 5 * np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    X = np.vstack([p1, p2]).astype(np.float32)
    return X


@pytest.fixture(scope="session")
def knn_graph(tiny_dataset):
    """Build the symmetric k-NN graph used by all tests."""
    from sklearn.neighbors import NearestNeighbors
    from scipy.sparse import csr_matrix
    nbrs = NearestNeighbors(n_neighbors=6, metric="cosine")
    nbrs.fit(tiny_dataset)
    G = nbrs.kneighbors_graph(tiny_dataset, mode="distance")
    G = G.minimum(G.T)  # symmetric
    return G


class TestIterativeClusterHlabelsBaseline:
    """Labels must be *exactly* the same string array."""

    def test_labels_match_baseline(self, knn_graph):
        from topological_cluster.cluster import iterative_cluster_hlabels
        # Load the canonical baseline outputs
        baseline_file = "tests/baseline_hlabels.npz"
        data = np.load(baseline_file, allow_pickle=True)
        expect_labels = data["labels"]  # object array

        got = iterative_cluster_hlabels(knn_graph, max_iter=5, num_iter=2, min_size=2)
        np.testing.assert_array_equal(
            got, expect_labels,
            err_msg="iterative_cluster_hlabels output changed — check partition logic",
        )


class TestIterativeClusterBaseline:
    def test_labels_match_baseline(self, knn_graph):
        from topological_cluster.cluster import iterative_cluster
        baseline_file = "tests/baseline_clusters.npz"
        data = np.load(baseline_file)
        expect_labels = data["labels"]  # int32 array

        got = iterative_cluster(knn_graph, max_iter=5, num_iter=2, min_size=2)
        np.testing.assert_array_equal(
            got, expect_labels,
            err_msg="iterative_cluster output changed — check partition logic",
        )


class TestMergeBaseline:
    @pytest.fixture(scope="class")
    def merge_data(self):
        """Synthetic points + labels for merge baseline."""
        from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper

        np.random.seed(42)
        X = np.random.randn(40, 5).astype(np.float32)

        model = TopologicalKNNClusterWrapper(
            n_neighbors=6, max_iter=3, num_iter=2, min_size=2,
        )
        labels = model.fit_predict(X)
        return labels, X

    def test_merge_small_clusters(self, merge_data):
        from topological_cluster.merge import merge_small_clusters_by_distance
        labels, X = merge_data

        baseline_file = "tests/baseline_merge.npz"
        data = np.load(baseline_file)
        expect = data["labels"]

        got = merge_small_clusters_by_distance(labels, X, min_size=5, k=10, max_distance=0.8, metric="cosine")
        np.testing.assert_array_equal(
            got.astype(str), expect.astype(str),
            err_msg="merge_small_clusters_by_distance output changed",
        )

    def test_iterative_merge(self, merge_data):
        from topological_cluster.merge import iterative_merge_distance_based
        labels, X = merge_data

        baseline_file = "tests/baseline_iterative_merge.npz"
        data = np.load(baseline_file)
        expect = data["labels"]

        got = iterative_merge_distance_based(labels, X, min_size=5, max_distance=0.8, metric="cosine", steps=5)
        np.testing.assert_array_equal(
            got.astype(str), expect.astype(str),
            err_msg="iterative_merge_distance_based output changed",
        )
