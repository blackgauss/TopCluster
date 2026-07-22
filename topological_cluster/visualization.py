from matplotlib import pyplot as plt
import numpy as np

def plot_top_clusters(X, labels, top_k_for_legend=5, max_plot=15,
                      other_alpha=0.05, noise_alpha=0.5, other_s=1, top_s=6, ax=None,
                      plot_noise=True):
    """
    Plot UMAP (or 2D) coordinates X with cluster labels.
    Behavior matches the provided cell: plot noise/smaller clusters faintly,
    highlight top clusters and show legend only for top_k_for_legend largest ones.

    Parameters
    - X: array-like shape (n_samples, 2) (if more dims given, first two cols used)
    - labels: 1D array-like of cluster labels (can be strings)
    - top_k_for_legend: how many of the largest clusters to show in legend
    - max_plot: how many top clusters to plot (others treated as "other")
    - other_alpha/other_s/top_s: plotting sizes/alpha for points
    - ax: optional matplotlib Axes to draw into
    - plot_noise: boolean, whether to plot noise points
    Returns (fig, ax)
    """
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError("X must be 2D with at least 2 columns")
    coords = X[:, :2]

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    else:
        fig = ax.figure

    unique, counts = np.unique(labels, return_counts=True)
    unique_mask = (unique != '-1')
    cluster_labels = unique[unique_mask]
    cluster_counts = counts[unique_mask]

    if cluster_labels.size > 0:
        order = np.argsort(-cluster_counts)
        top_labels = cluster_labels[order][:max_plot]
        top_legend_labels = set(top_labels[:top_k_for_legend])
    else:
        top_labels = np.array([], dtype=labels.dtype)
        top_legend_labels = set()

    # -1 is noise label
    noise_mask = (labels == '-1')
    mask_top = np.isin(labels, top_labels)
    mask_other = ~mask_top & ~noise_mask

    # plot noise points if requested
    if plot_noise and noise_mask.any():
        ax.scatter(coords[noise_mask, 0], coords[noise_mask, 1],
                   s=other_s, alpha=noise_alpha, color='black', marker='x', rasterized=True)

    # plot other non-noise clusters as low-alpha points
    if mask_other.any():
        ax.scatter(coords[mask_other, 0], coords[mask_other, 1],
                   s=other_s, alpha=other_alpha, color='lightgray', marker='o', rasterized=True)

    # prepare counts lookup
    label_counts = dict(zip(unique, counts))

    # plot top clusters; only top_legend_labels get legend entries
    for lbl in top_labels:
        m = (labels == lbl)
        if not m.any():
            continue
        if lbl in top_legend_labels:
            ax.scatter(coords[m, 0], coords[m, 1],
                       s=top_s, alpha=0.6,
                       label=f'Cluster {lbl} ({label_counts.get(lbl,0)})')
        else:
            ax.scatter(coords[m, 0], coords[m, 1],
                       s=top_s, alpha=0.6, label='_nolegend_')

    ax.set_title('UMAP projection with Topological Clustering labels (legend: top clusters)')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')

    if len(top_legend_labels) > 0:
        ax.legend(markerscale=3, fontsize='small', loc='best', ncol=1)

    fig.tight_layout()
    return fig, ax