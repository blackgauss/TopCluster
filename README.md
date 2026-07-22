# topological_cluster

A Python package for **topological clustering** of high-dimensional embeddings.
It finds persistent semantic substructure in data that lacks well-separated
clusters (e.g. web-page embeddings).

The algorithm proceeds in three phases:

1. **Partition** — build a k-NN graph, trace 0th persistent homology to find
   critical radii, recursively split the largest connected component.
2. **Merge** — merge small/over-cut clusters into nearby large ones by k-NN,
   label ambiguous points as noise.
3. **Visualize** — plot 2D projections with cluster annotation.

## Installation

```bash
pip install -r requirements.txt
```

**Requirements:**

| Package | Purpose |
|---------|---------|
| numpy>=1.26 | Numerical arrays |
| scipy>=1.13 | Sparse graphs, connected components |
| scikit-learn>=1.4 | NearestNeighbors, NearestCentroid |
| ripser>=0.6 | Persistent homology |
| matplotlib>=3.8 | Visualization |

No `setup.py` or `pyproject.toml` is provided. Import the package directly:

```bash
pip install -e .
```

from the repo root, or add it to `PYTHONPATH`:

```bash
PYTHONPATH=. python script.py
```

## Quick Start

### Sklearn-style API

```python
import numpy as np
from topological_cluster import TopologicalKNNClusterWrapper

# Random 200 embeddings in 64 dimensions
X = np.random.randn(200, 64).astype(np.float32)

model = TopologicalKNNClusterWrapper(
    n_neighbors=20,    # k for k-NN graph
    max_iter=100,      # max recursive splits
    num_iter=10,       # persistence iterations
    min_size=0,        # stop split if component < min_size
    metric='cosine',   # distance metric
    normalize_features=False,
)

labels = model.fit_predict(X)
print(f"Clusters: {model.n_clusters_}")
# labels.shape == (200,) — strings like "0_0", "1_3"
```

### Merge small clusters (noise reduction)

```python
from topological_cluster import merge_small_clusters_by_distance

merged = merge_small_clusters_by_distance(
    labels, X, min_size=50, k=5,
    max_distance=0.5, metric='cosine',
)

# Or iteratively for progressively stricter thresholds:
from topological_cluster import iterative_merge_distance_based

merged = iterative_merge_distance_based(
    labels, X, min_size=50, max_distance=0.5,
    metric='cosine', steps=10,
)

# "-1" labels indicate noise/unassigned points
```

### Visualization

```python
import umap
from topological_cluster import plot_top_clusters

reducer = umap.UMAP(n_components=2)
X_2d = reducer.fit_transform(X)

fig, ax = plot_top_clusters(
    X_2d, merged,
    top_k_for_legend=5,
    max_plot=15,
    plot_noise=True,
)
fig.show()
```

### Direct algorithm entry-points

```python
from topological_cluster import iterative_cluster, iterative_cluster_hlabels
from sklearn.neighbors import NearestNeighbors

nbrs = NearestNeighbors(n_neighbors=20, metric="cosine")
nbrs.fit(X)
G = nbrs.kneighbors_graph(X, mode="distance")
G = G.minimum(G.T)  # symmetric

# Integer labels
labels_int = iterative_cluster(G, max_iter=100, num_iter=10, min_size=2)

# String labels like "0_0", "0_1"
labels_str = iterative_cluster_hlabels(G, max_iter=100, num_iter=10, min_size=2)
```

## Module API

### `topological_cluster.cluster`

| Function | Returns | Description |
|----------|---------|-------------|
| `iterative_cluster(G, max_iter, num_iter, min_size)` | `np.ndarray[int]` | Main entry — integer labels 0,1,2,... |
| `iterative_cluster_hlabels(G, max_iter, num_iter, min_size)` | `np.ndarray[str]` | Same — string labels `"i_j"` |

Internal helpers (may change):

- `extract_subgraph(G, indices)` — induced subgraph by node indices
- `prune_graph(G, radius)` — zero out edges above radius
- `find_critical_radius_fast(deaths, thresh, d_r)` — steepest drop in alive count
- `persistence_fast(births, deaths, max_r, num_samples)` — mode radius
- `iterate_radius(births, deaths, max_r, num_iter, d_r)` — min/max radius
- `cluster_graph(G, births, deaths, max_r, num_iter, d_r)` — returns (radius, labels)

### `topological_cluster.cluster_wrapper`

```python
class TopologicalKNNClusterWrapper(BaseEstimator, ClusterMixin):
    def __init__(self, n_neighbors=20, max_iter=100, num_iter=10,
                 min_size=0, metric='cosine', normalize_features=False):
        ...
    def fit(self, X, y=None): ...
    def fit_predict(self, X, y=None): ...
```

Full sklearn compatibility — supports `set_params`, `get_params`,
cross-validation, `GridSearchCV`, etc.

### `topological_cluster.merge`

| Function | Description |
|----------|-------------|
| `merge_small_clusters_by_distance(labels, X, min_size, k, max_distance, metric)` | Merge small clusters into nearby large ones in one pass |
| `iterative_merge_distance_based(labels, X, min_size, max_distance, metric, steps)` | Iteratively merge, incrementally growing `min_size` each step |

Both return `np.ndarray` of labels. Small/stranded points are labelled `"-1"` (noise).

### `topological_cluster.visualization`

```python
def plot_top_clusters(X, labels, top_k_for_legend=5, max_plot=15,
                      other_alpha=0.05, noise_alpha=0.5,
                      other_s=1, top_s=6, ax=None, plot_noise=True):
```

Plots 2D coordinates with cluster annotation. Noise points (label `"-1"`)
rendered as black `x`. Smaller clusters shown faintly. Returns `(fig, ax)`.

## Running Tests

```bash
# All tests (27 unit + 4 baseline regression)
python -m pytest tests/ -v

# Baseline-only (checks algorithm outputs haven't drifted)
python -m pytest tests/test_baseline.py -v
```

To regenerate baselines after an intentional algorithm change:

```bash
python tests/regenerate_baseline.py
```

## Known Issues

1. **`n_clusters_` bug (fixed)** — `merge.py` still uses `-1` (int) as noise in some
   code paths while `iterative_cluster_hlabels` uses `"-1"` (string).
   `n_clusters_` was counting against `!= -1` which is a no-op for string arrays.
2. **`iterative_merge_distance_based` loop** — `range(1, min_size+steps, steps)` with
   `min_size_iter = iteration+1` incrementally grows `min_size` each iteration.
   Semantically correct but opaque.
3. **No package setup** — missing `setup.py` / `pyproject.toml`. Install with
   `pip install -e .` from repo root or set `PYTHONPATH`.

## License

See [LICENSE](LICENSE) file in the repository root.
