# AGENTS.md — Topological Clustering

## Project

**topological_cluster** — A Python package implementing topological clustering
for  high-dimensional text embeddings. It finds persistent semantic substructure
in data that lacks well-separated clusters (e.g. web-page embeddings).

The algorithm is described in the companion report (not in this repo) and
proceeds in three phases:
  1. **Partition** — build a k-NN graph, trace 0th persistent homology to find
     critical radii, recursively split the largest component.
  2. **Merge** — merge small/over-cut clusters into nearby large ones by k-NN,
     label ambiguous points as noise.
  3. **Visualize** — plot UMAP projections with cluster annotation.

---

## Current structure

```
topological_cluster/
    cluster.py            # Core recursive-partition algorithm + helpers
    cluster_wrapper.py    # sklearn BaseEstimator wrapper
    merge.py              # Post-processing merge routines
    visualization.py      # matplotlib plotting helpers
    requirements.txt      # (project root) — full jupyter kernel dump
```

**NOTE:** No `__init__.py` exists. The module is not importable via
`import topological_cluster` — you must use
`sys.path.append(…)` or relative imports within the package.

---

## Module API

### `topological_cluster.cluster` (public)
These are the *only* functions consumers should call directly:

| Function | Signature | Purpose |
|----------|-----------|---------|
| `iterative_cluster_hlabels(G, max_iter, num_iter, min_size)` | `csr_matrix → object[]` | Main entry-point. Builds persistent homology, recursively cuts the largest connected component, returns string labels `"iter_cluster_id"`. |
| `iterative_cluster(G, max_iter, num_iter, min_size)` | `csr_matrix → int[]` | Same as above but with integer labels. |

**Internal helpers** (may change without notice):
- `extract_subgraph(G, indices)` — induced subgraph by node indices
- `prune_graph(G, radius)` — zero out edges > radius
- `find_critical_radius_fast(deaths, thresh, d_r)` — steepest drop in alive count
- `persistence_fast(births, deaths, max_r, num_samples)` — mode radius
- `iterate_radius(births, deaths, max_r, num_iter, d_r)` — min/max radius
- `cluster_graph(G, births, deaths, max_r, num_iter, d_r)` — return (r, labels)

### `topological_cluster.cluster_wrapper` (public)

```python
from topological_cluster.cluster_wrapper import TopologicalKNNClusterWrapper

model = TopologicalKNNClusterWrapper(
    n_neighbors=20,   # k for k-NN graph
    max_iter=100,     # max recursive splits
    num_iter=10,      # persistence iterations
    min_size=0,       # stop split if component < min_size
    metric='cosine',  # distance metric
    normalize_features=False,
)
model.fit(X)               # X: (n, d) float array
labels = model.labels_     # object[] of strings like "0_0", "1_3"
n_clusters = model.n_clusters_
```

This is a full sklearn `BaseEstimator` — supports `set_params`, `get_params`,
`fit_predict`, grid-search, etc.

### `topological_cluster.merge` (public)

```python
from topological_cluster.merge import merge_small_clusters_by_distance, iterative_merge_distance_based

# Merge small clusters (< min_size) into nearby large clusters (>= min_size)
new_labels = merge_small_clusters_by_distance(
    labels, X, min_size=75, k=5, max_distance=0.4, metric='cosine',
)

# Or iteratively:
new_labels = iterative_merge_distance_based(
    labels, X, min_size=75, max_distance=0.4, metric='cosine', steps=10,
)
```

Returns a 1-D array of labels. Small/stranded points are set to `"-1"`.

### `topological_cluster.visualization` (public)

```python
from topological_cluster.visualization import plot_top_clusters

fig, ax = plot_top_clusters(
    X_2d,          # (n, 2) UMAP coords
    labels,        # 1-D labels (strings ok, "-1" = noise)
    top_k_for_legend=5,
    max_plot=15,
    plot_noise=True,
    ax=None,       # pass an existing matplotlib Axes to draw on
)
```

Returns `(fig, ax)`. Caller owns `fig`.

---

## Known issues / quirks

1. **noise-label inconsistency** — `cluster_wrapper` and `merge.py` use
   `"-1"` (string) in some paths and `-1` (int) in others. The merge
   functions always output strings; the clustering functions output strings
   via `iterative_cluster_hlabels`. The wrapper's `n_clusters_` counts
   `unique_labels != -1` which is a no-op for string labels (all pass).
2. **`iterative_merge_distance_based` loop** — `range(1, min_size+steps,
   steps)` with `min_size_iter = iteration+1` is a convoluted way to
   incrementally grow `min_size` each iteration. Semantically correct but
   opaque.
3. **Dead code** — `find_critical_radius` and `persistence` in `cluster.py`
   are slow python-loop originals superseded by `_fast` vectorized versions.
4. **no `__init__.py`** — the package has no namespace. Importing the
   top-level package does nothing.
5. **requirements is full kernel dump** — should only list library deps that
   this package needs (numpy, scipy, scikit-learn, ripser, matplotlib).

---

## Dependencies

| Package | Used for |
|---------|----------|
| numpy | Array ops |
| scipy | Sparse graphs, connected_components |
| scikit-learn | NearestNeighbors, PCA, metrics |
| ripser | Persistent homology computation |
| matplotlib | Visualization |

(Not needed at runtime: jupyter, pandas, umap-learn, persim — these were used
for the notebook-based report, *not* the clustering module.)

---

## Running tests

```bash
.venv/bin/python -m pytest tests/ -v
```

Tests cover all four modules: core algorithm, sklearn wrapper, merge
post-processing, and visualization plotting.

---

## Refactor plan (minimal, in-progress)

- [x] Create `AGENTS.md`
- [ ] Add `topological_cluster/__init__.py` with public exports
- [ ] Remove dead `find_critical_radius` and `persistence`
- [ ] Deduplicate `iterative_cluster` / `iterative_cluster_hlabels` into one function with a `label_type` param
- [ ] Fix `n_clusters_` bug in the wrapper
- [ ] Clean up `requirements.txt` (only library deps)
- [ ] Standardise noise label to string `"-1"` everywhere and fix `merge.py` to use strings
- [ ] Move `visualization.py` tests to an `extra` group (requires display-free backend)
