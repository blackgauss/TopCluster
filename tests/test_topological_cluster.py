import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================================
# cluster.py  -  helper / pure functions
# ============================================================================

class TestExtractSubgraph:
    def test_small_subgraph(self):
        from topological_cluster.cluster import extract_subgraph
        G = np.array([[0, 0.3, 0.5], [0.3, 0, 0.1], [0.5, 0.1, 0.0]])
        G_csr = self._sparse(G)
        g = extract_subgraph(G_csr, np.array([0, 2]))
        assert g is not None
        assert g.shape == (2, 2)
        np.testing.assert_almost_equal(g.toarray()[0, 1], 0.5)  # dist 0-2

    @staticmethod
    def _sparse(arr):
        from scipy.sparse import csr_matrix
        return csr_matrix(arr)


class TestPruneGraph:
    def test_prune_threshold(self):
        from topological_cluster.cluster import prune_graph
        arr = np.array([[0, 0.1, 0.6], [0.1, 0, 0.2], [0.6, 0.2, 0]])
        from scipy.sparse import csr_matrix
        G = csr_matrix(arr)
        P = prune_graph(G, 0.15)
        assert P[0, 2] == 0  # pruned > 0.15
        assert P[0, 1] == 0.1


class TestFindCriticalRadius:
    def test_monotonic_death(self):
        from topological_cluster.cluster import find_critical_radius_fast
        deaths = np.array([0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0])
        r = find_critical_radius_fast(deaths, 2.0, 500)
        assert 0.0 < r < 2.0

    def test_all_die_early(self):
        from topological_cluster.cluster import find_critical_radius_fast
        deaths = np.array([0.1, 0.15, 0.2, 0.25])
        r = find_critical_radius_fast(deaths, 0.3, 50)
        assert r >= 0


# ============================================================================
# cluster.py  -  persistence helpers
# ============================================================================

class TestPersistenceFast:
    def test_single_component(self):
        from topological_cluster.cluster import persistence_fast
        births = np.array([0.0])
        deaths = np.array([0.5])
        r, mode = persistence_fast(births, deaths, 1.0)
        assert r >= 0
        assert mode == 1

    def test_no_finite_deaths(self):
        from topological_cluster.cluster import persistence_fast
        births = np.array([0.0])
        deaths = np.array([np.inf])
        r, _ = persistence_fast(births, deaths, 1.0)
        assert r == 0


# ============================================================================
# cluster.py  -  iterate_radius
# ============================================================================

class TestIterateRadius:
    def test_basic(self):
        from topological_cluster.cluster import iterate_radius
        births = np.array([0.0, 0.1, 0.05])
        deaths = np.array([0.3, 0.8, 0.5])
        mn, mx = iterate_radius(births, deaths, 1.0, num_iterations=3)
        assert mn <= mx
        assert mn >= 0
        assert mx <= 1.0


# ============================================================================
# cluster.py  -  cluster_graph
# ============================================================================

class TestClusterGraph:
    def test_trivial_graph(self):
        from topological_cluster.cluster import cluster_graph
        arr = np.array([[0, 0.1], [0.1, 0]])
        from scipy.sparse import csr_matrix
        G = csr_matrix(arr)
        births = np.array([0.0])
        deaths = np.array([0.5])
        r, lbl = cluster_graph(G, births, deaths, 1.0, num_iterations=0, d_r=50)
        assert lbl.shape == (2,)


# ============================================================================
# cluster.py  -  iterative_cluster / iterative_cluster_hlabels
# ============================================================================

class TestIterativeClusterHlabels:
    def test_two_clear_clusters(self):
        from topological_cluster.cluster import iterative_cluster_hlabels

        # Create two very well-separated clusters
        np.random.seed(42)
        p1 = np.random.randn(10, 3) + 1 * np.array([1.0, 0, 0])
        p2 = np.random.randn(10, 3) - 1 * np.array([1.0, 0, 0])
        X = np.vstack([p1, p2]).copy()

        # Build a sparse k-NN graph
        from sklearn.neighbors import NearestNeighbors
        from scipy.sparse import csr_matrix
        nbrs = NearestNeighbors(n_neighbors=3, metric="cosine")
        nbrs.fit(X)
        G = nbrs.kneighbors_graph(X, mode="distance")
        G = G.minimum(G.T)

        labels = iterative_cluster_hlabels(G, max_iter=5, num_iter=2, min_size=2)
        assert labels.shape[0] == 20
        unique = set(labels)
        # expect >= 2 distinct labels (two clusters)
        assert len(unique) >= 2

    def test_single_component_behavior(self):
        # Points lying on same direction -> small cosine distances
        # The algorithm should produce few clusters for very similar points
        from topological_cluster.cluster import iterative_cluster_hlabels
        # All nearly identical direction vectors
        X = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.01, 0.0],
            [1.0, 0.0, 0.01],
            [1.0, 0.02, 0.0],
            [1.0, 0.0, 0.02],
        ], dtype=np.float32)

        from sklearn.neighbors import NearestNeighbors
        from scipy.sparse import csr_matrix
        nbrs = NearestNeighbors(n_neighbors=2, metric="cosine")
        nbrs.fit(X)
        G1 = nbrs.kneighbors_graph(X, mode="distance")
        G = G1.minimum(G1.T)

        labels = iterative_cluster_hlabels(G, max_iter=2, num_iter=1, min_size=2)
        # All points should get a label
        assert len(labels) == 5

    def test_label_format(self):
        from topological_cluster.cluster import iterative_cluster_hlabels
        X = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.3, 0.3, 0.3]])

        from sklearn.neighbors import NearestNeighbors
        from scipy.sparse import csr_matrix
        nbrs = NearestNeighbors(n_neighbors=2, metric="cosine")
        nbrs.fit(X)
        G = nbrs.kneighbors_graph(X, mode="distance")
        G = G.minimum(G.T)

        labels = iterative_cluster_hlabels(G, max_iter=2, num_iter=1, min_size=2)
        # string labels like "0_0", "0_1"
        for lbl in labels:
            assert isinstance(lbl, str)


# ============================================================================
# cluster_wrapper.py  -  TopologicalKNNClusterWrapper
# ============================================================================

class TestTopologicalKNNClusterWrapper:
    def test_fit_predict_two_clusters(self):
        from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper
        np.random.seed(42)
        p1 = np.random.randn(40, 6) + 5 * np.array([1, 1, 0, 0, 0, 0])
        p2 = np.random.randn(40, 6) - 5 * np.array([1, 1, 0, 0, 0, 0])
        X = np.vstack([p1, p2]).astype(np.float32)

        model = TopologicalKNNClusterWrapper(n_neighbors=6, max_iter=5, num_iter=2, min_size=2)
        labels = model.fit_predict(X)
        assert len(labels) == 80
        assert model.n_clusters_ >= 1

    def test_params(self):
        from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper
        model = TopologicalKNNClusterWrapper()
        params = model.get_params()
        assert params["n_neighbors"] == 20
        assert params["metric"] == "cosine"

    def test_set_params(self):
        from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper
        model = TopologicalKNNClusterWrapper()
        model.set_params(n_neighbors=10, metric="euclidean")
        assert model.n_neighbors == 10
        assert model.metric == "euclidean"

    def test_invalid_param(self):
        from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper
        model = TopologicalKNNClusterWrapper()
        with pytest.raises(ValueError):
            model.set_params(bogus_param=1)

    def test_noise_in_labels(self):
        """After clustering and merging, some points may be '-1' (noise)."""
        from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper
        np.random.seed(0)
        X = np.random.randn(50, 5).astype(np.float32)
        model = TopologicalKNNClusterWrapper(n_neighbors=5, max_iter=3, num_iter=2, min_size=5)
        labels = model.fit_predict(X)
        assert hasattr(model, "labels_")
        assert hasattr(model, "n_clusters_")

    def test_fit_returns_self(self):
        from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper
        X = np.random.randn(20, 4).astype(np.float32)
        model = TopologicalKNNClusterWrapper(n_neighbors=5, max_iter=1, num_iter=1)
        assert model.fit(X) is model

    def test_normalize_features(self):
        from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper
        X = np.array([[1.0, 0, 0], [0, 100.0, 0], [0, 0, 1000.0]]).astype(np.float32)
        model = TopologicalKNNClusterWrapper(
            n_neighbors=2, max_iter=1, num_iter=1, normalize_features=True
        )
        labels = model.fit_predict(X)
        assert len(labels) == 3


# ============================================================================
# merge.py  -  merge_small_clusters_by_distance
# ============================================================================

class TestMergeSmallClusters:
    def test_no_small_clusters(self):
        from topological_cluster.merge import merge_small_clusters_by_distance
        labels = np.array([0, 0, 1, 1])
        X = np.array([[0, 0], [0.1, 0.1], [1, 1], [1.1, 1.1]], dtype=np.float32)
        out = merge_small_clusters_by_distance(labels, X, min_size=2)
        np.testing.assert_array_equal(out, labels)

    def test_empty_labels(self):
        from topological_cluster.merge import merge_small_clusters_by_distance
        out = merge_small_clusters_by_distance(np.array([]), np.array([]).reshape(0, 2))
        assert len(out) == 0

    def test_all_noise(self):
        from topological_cluster.merge import merge_small_clusters_by_distance
        labels = np.array([-1, -1, -1])
        X = np.zeros((3, 2), dtype=np.float32)
        out = merge_small_clusters_by_distance(labels, X, min_size=2)
        np.testing.assert_array_equal(out, -1)

    def test_cluster_2_points(self):
        from topological_cluster.merge import merge_small_clusters_by_distance
        # One large cluster, one small cluster close to it, and one far away
        X = np.array([
            [0, 0], [0.01, 0],       # small cluster 0 (2 pts, < min_size=5)
            [1, 0], [1.1, 0],        # large cluster 1 (2 pts >= min_size=5 is false)
            [2, 0], [2.1, 0],        # large cluster 2 (2 pts >= min_size=2)
            [3, 0],                  # large cluster 3 (1 pt < min_size=2)
            # a noisy point far away
            [50, 0],
        ], dtype=np.float32)
        # Actually build with realistic sizes: min_size=2
        # cluster 0: 2 pts (>= min_size=2 -> large)
        # cluster 1: 2 pts (>= min_size=2 -> large)
        # cluster -1: noise
        X2 = np.array([
            [0, 0], [0.1, 0],                   # large cluster 0
            [2, 0], [2.1, 0],                   # large cluster 1
            [1, 0],                              # small cluster 2 (merged to large)
            [50, 0],                              # noise -1
        ], dtype=np.float32)
        labels2 = np.array([0, 0, 1, 1, 2, -1])
        out2 = merge_small_clusters_by_distance(labels2, X2, min_size=2, k=2, max_distance=1.5)
        # small cluster 2 should merge to nearest large (either 0 or 1)
        assert set(np.unique(out2)) <= {0, 1, -1}


# ============================================================================
# merge.py  -  iterative_merge_distance_based
# ============================================================================

class TestIterativeMerge:
    def test_returns_array(self):
        from topological_cluster.merge import iterative_merge_distance_based
        labels = np.array([0, 0, 0, 1])
        X = np.array([[0, 0], [0.1, 0], [0.2, 0], [10, 0]], dtype=np.float32)
        out = iterative_merge_distance_based(labels, X, min_size=1, max_distance=5.0, steps=1)
        assert isinstance(out, np.ndarray)
        assert len(out) == 4


# ============================================================================
# visualization.py  -  plot_top_clusters
# ============================================================================

class TestPlotTopClusters:
    def test_basic_plot(self):
        from topological_cluster.visualization import plot_top_clusters
        np.random.seed(0)
        X = np.random.randn(30, 2)
        labels = np.array([f"c{i}" for i in np.random.randint(0, 3, 30)])
        fig, ax = plot_top_clusters(X, labels, plot_noise=False)
        assert fig is not None
        assert ax is not None
        plt.close(fig)

    def test_raises_on_1d(self):
        from topological_cluster.visualization import plot_top_clusters
        with pytest.raises(ValueError):
            plot_top_clusters(np.array([1, 2, 3]), np.array([0, 0, 1]))

    def test_noise_plotting(self):
        from topological_cluster.visualization import plot_top_clusters
        X = np.array([[0, 0], [1, 1], [-1, -1]])  # last point is noise
        labels = np.array(["a", "a", "-1"])
        fig, ax = plot_top_clusters(X, labels, plot_noise=True)
        assert fig is not None
        plt.close(fig)

    def test_with_ax(self):
        import matplotlib.pyplot as plt
        from topological_cluster.visualization import plot_top_clusters
        X = np.random.randn(10, 2)
        labels = np.array(["x", "x", "y", "y", "z", "z", "a", "b", "c", "d"])
        fig, ax = plt.subplots()
        out = plot_top_clusters(X, labels, ax=ax, plot_noise=False)
        fig_out, ax_out = out
        assert fig_out is fig
        assert ax_out is ax
        plt.close(fig)
