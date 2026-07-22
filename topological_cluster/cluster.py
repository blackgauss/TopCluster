import numpy as np
from ripser import ripser
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from collections import Counter


def extract_subgraph(G: csr_matrix, indices: np.ndarray) -> csr_matrix | None:
    """
    Extracts the subgraph of G induced by the given node indices.
    """
    if len(indices) == 0:
        return None
    indices = np.array(indices)
    G_subgraph = G[indices, :][:, indices]

    return G_subgraph


def prune_graph(G: csr_matrix, radius: float) -> csr_matrix:
    """
    Prunes a distance matrix graph at radius r.
    """
    G_pruned = G.copy()
    G_pruned.data[G_pruned.data > radius] = 0
    G_pruned.eliminate_zeros()
    return G_pruned


# ---
def find_critical_radius(deaths: np.ndarray, thresh: float, d_r: int) -> float:
    """
    Find radius at which most components die off (steepest drop in alive count).
    """
    def num_alive(r):
        alive = deaths > r
        return int(sum(alive))

    pruning_radii = np.linspace(0, thresh, d_r)
    alive_counts = [num_alive(r) for r in pruning_radii]
    derivative = np.diff(alive_counts)
    critical_index = np.argmin(derivative)
    r = (pruning_radii[critical_index] + pruning_radii[critical_index + 1]) / 2
    return r


def find_critical_radius_fast(
    deaths, thresh, d_r=500
):  
    radii = np.linspace(0, thresh, d_r)
    alive_matrix = deaths[None, :] > radii[:, None]
    alive_counts = np.sum(alive_matrix, axis=1)
    derivative = np.diff(alive_counts)
    critical_index = np.argmin(derivative)
    return (radii[critical_index] + radii[critical_index + 1]) / 2


def persistence(
    births: np.ndarray, deaths: np.ndarray, max_r: float, num_samples: int = 500
) -> tuple[float, int]:
    def alive_count(r, births, deaths):
        alive = (births <= r) & (deaths > r)
        return int(sum(alive))

    def top_frequent(array, n):
        unique_values, counts = np.unique(array, return_counts=True)
        sorted_indices = np.argsort(counts)[::-1]
        sorted_unique_values = unique_values[sorted_indices]
        return sorted_unique_values[:n]

    max_radius = max_r
    radii = np.linspace(0, max_radius, num_samples)
    alive_counts = [alive_count(r, births, deaths) for r in radii]
    mode_count = top_frequent(alive_counts, 1)[0]
    target = int(mode_count)
    matching_indices = [i for i, v in enumerate(alive_counts) if v == (target)]
    matching_radii = radii[matching_indices] if matching_indices else np.array([])
    return min(matching_radii), mode_count


def persistence_fast(births, deaths, max_r, num_samples=500):
    def top_frequent(array, n):
        unique_values, counts = np.unique(array, return_counts=True)
        sorted_indices = np.argsort(counts)[::-1]
        sorted_unique_values = unique_values[sorted_indices]
        return sorted_unique_values[:n]

    radii = np.linspace(0, max_r, num_samples)
    birth_matrix = births[None, :] <= radii[:, None]
    death_matrix = deaths[None, :] > radii[:, None]
    alive_counts = np.sum(birth_matrix & death_matrix, axis=1)

    # Use the SAME top_frequent function as the original
    mode_count = top_frequent(alive_counts, 1)[0]

    matching_radii = radii[alive_counts == mode_count]
    return np.min(matching_radii) if len(matching_radii) > 0 else 0, mode_count


def iterate_radius(
    births: np.ndarray,
    deaths: np.ndarray,
    initial_max_r: float,
    num_iterations: int,
    d_r: int = 500,
):
    """
    Iteratively find min_r and max_r using persistence.
    """
    min_r = find_critical_radius_fast(deaths, initial_max_r, d_r)
    max_r = persistence_fast(births, deaths, initial_max_r, d_r)[0]
    for _ in range(num_iterations):
        deaths_rescaled = np.array([d if d <= max_r else float("inf") for d in deaths])
        max_r_copy = persistence_fast(births, deaths_rescaled, max_r, d_r)[0]
        if max_r_copy <= min_r:
            max_r = min_r
            break
        max_r = max_r_copy
    return min_r, max_r


def cluster_graph(
    G: csr_matrix,
    births: np.ndarray,
    deaths: np.ndarray,
    max_r: float,
    num_iterations: int,
    d_r: int,
) -> tuple[float, np.ndarray]:
    """
    Prunes G at radius r found by iterating persistence and returns connected components labels.
    """
    r = iterate_radius(births, deaths, max_r, num_iterations, d_r=d_r)[1]
    G_pruned = prune_graph(G, r)
    labels = connected_components(G_pruned)[1]
    return r, labels


def iterative_cluster(G, max_iter=100, num_iter=5, min_size=2):
    """
    Iteratively cut the largest component and return global labels for all nodes in G.
    At each iteration, non-largest components are frozen and assigned unique labels.
    The largest component is extracted and further split until convergence or max_iter.
    """
    res = ripser(G, maxdim=0, thresh=1.0, distance_matrix=True, metric="cosine")
    births = res["dgms"][0][:, 0]
    deaths = res["dgms"][0][:, 1]
    # take max_r as longest finite death
    finite_deaths = deaths[np.isfinite(deaths)]
    max_r = np.max(finite_deaths) if finite_deaths.size > 0 else 1.0

    n = G.shape[0]
    global_labels = np.full(n, -1, dtype=np.int32)

    # current working graph and mapping from its node indices to original graph indices
    G_current = G
    current_indices = np.arange(n, dtype=np.int32)

    next_label = 0

    for it in range(max_iter):
        if G_current is None or G_current.shape[0] == 0:
            break
        max_r, lbls = cluster_graph(G_current, births, deaths, max_r, num_iter, d_r=500)
        labels_current = np.asarray(lbls, dtype=np.int32)
        unique, counts = np.unique(labels_current, return_counts=True)

        # pick largest component (mode)
        largest_idx = np.argmax(counts)
        largest_label = unique[largest_idx]
        largest_mask = labels_current == largest_label
        largest_local_indices = np.where(largest_mask)[0]

        # assign labels for all other components (freeze them)
        for lbl in unique:
            if lbl == largest_label:
                continue
            mask = labels_current == lbl
            orig_inds = current_indices[mask]
            if orig_inds.size:
                global_labels[orig_inds] = next_label
                next_label += 1

        # If largest component didn't shrink or is too small, finalize and stop
        if (
            len(largest_local_indices) == len(current_indices)
            or len(largest_local_indices) < min_size
        ):
            # assign remaining nodes a final label
            remaining_orig = current_indices[largest_mask]
            if remaining_orig.size:
                global_labels[remaining_orig] = next_label
                next_label += 1
            break

        # prepare for next iteration: focus on largest component
        new_current_indices = current_indices[largest_local_indices]
        G_next = extract_subgraph(G_current, largest_local_indices)

        # update state
        current_indices = new_current_indices
        G_current = G_next

        # safety: if G_current becomes None or empty, assign remaining and break
        if G_current is None or G_current.shape[0] == 0:
            if current_indices.size:
                global_labels[current_indices] = next_label
                next_label += 1
            break

    # assign any still-unassigned nodes (if any) to a final label
    unassigned = np.where(global_labels == -1)[0]
    if unassigned.size:
        global_labels[unassigned] = next_label
    return global_labels


def iterative_cluster_hlabels(G, max_iter=100, num_iter=5, min_size=2):
    """
    Iteratively cut the largest component and return global labels for all nodes in G.
    At each iteration, non-largest components are frozen and assigned unique string labels
    of the form "{iteration}_{cluster_id}".
    """
    res = ripser(G, maxdim=0, thresh=1.0, distance_matrix=True, metric="cosine")
    births = res["dgms"][0][:, 0]
    deaths = res["dgms"][0][:, 1]
    # take max_r as longest finite death
    finite_deaths = deaths[np.isfinite(deaths)]
    max_r = np.max(finite_deaths) if finite_deaths.size > 0 else 1.0

    n = G.shape[0]
    # use object dtype to hold string labels reliably
    global_labels = np.full(n, "", dtype=object)

    # current working graph and mapping from its node indices to original graph indices
    G_current = G
    current_indices = np.arange(n, dtype=np.int32)

    next_label = 0

    for it in range(max_iter):
        if G_current is None or G_current.shape[0] == 0:
            break
        max_r, lbls = cluster_graph(G_current, births, deaths, max_r, num_iter, d_r=500)
        labels_current = np.asarray(lbls, dtype=np.int32)
        unique, counts = np.unique(labels_current, return_counts=True)

        # pick largest component (mode)
        largest_idx = np.argmax(counts)
        largest_label = unique[largest_idx]
        largest_mask = labels_current == largest_label
        largest_local_indices = np.where(largest_mask)[0]

        # assign labels for all other components (freeze them)
        for lbl in unique:
            if lbl == largest_label:
                continue
            mask = labels_current == lbl
            orig_inds = current_indices[mask]
            if orig_inds.size:
                global_labels[orig_inds] = f"{it}_{next_label}"
                next_label += 1

        # If largest component didn't shrink or is too small, finalize and stop
        if (
            len(largest_local_indices) == len(current_indices)
            or len(largest_local_indices) < min_size
        ):
            # assign remaining nodes a final label for this iteration
            remaining_orig = current_indices[largest_mask]
            if remaining_orig.size:
                global_labels[remaining_orig] = f"{it}_{next_label}"
                next_label += 1
            break

        # prepare for next iteration: focus on largest component
        new_current_indices = current_indices[largest_local_indices]
        G_next = extract_subgraph(G_current, largest_local_indices)

        # update state
        current_indices = new_current_indices
        G_current = G_next

        # safety: if G_current becomes None or empty, assign remaining and break
        if G_current is None or G_current.shape[0] == 0:
            if current_indices.size:
                global_labels[current_indices] = f"{it}_{next_label}"
                next_label += 1
            break

    # assign any still-unassigned nodes (if any) to a final label
    unassigned = np.where(global_labels == "")[0]
    if unassigned.size:
        global_labels[unassigned] = f"final_{next_label}"
    return global_labels