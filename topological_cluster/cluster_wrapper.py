"""
Simple sklearn wrapper around the original iterative_cluster function.
This ensures 100% identical logic.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array
from sklearn.preprocessing import normalize
from topological_cluster.cluster import iterative_cluster, iterative_cluster_hlabels


class TopologicalKNNClusterWrapper(BaseEstimator, ClusterMixin):
    """
    Direct sklearn wrapper around the original iterative_cluster function.
    This guarantees identical results by using the exact same code.
    """
    
    def __init__(self, n_neighbors=20, max_iter=100, num_iter=10, min_size=0, 
                 metric='cosine', normalize_features=False):
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.num_iter = num_iter
        self.min_size = min_size
        self.metric = metric
        self.normalize_features = normalize_features
    
    def _build_knn_graph(self, X):
        """Build k-NN distance graph exactly like the comparison code."""
        nbrs = NearestNeighbors(
            n_neighbors=self.n_neighbors, 
            algorithm='auto', 
            metric=self.metric
        )
        nbrs.fit(X)
        G = nbrs.kneighbors_graph(X, mode='distance')
        G_mutual = G.minimum(G.T)  # Ensure the graph is symmetric
        return G_mutual

    def fit(self, X, y=None):
        """Fit the clustering model to data."""
        X = check_array(X, accept_sparse='csr')
        
        if self.normalize_features:
            X = normalize(X, axis=1)
        
        # Build k-NN graph exactly like original comparison
        self.knn_graph_ = self._build_knn_graph(X)
        
        # Use the original iterative_cluster function directly
        self.labels_ = iterative_cluster_hlabels(
            self.knn_graph_, 
            max_iter=self.max_iter, 
            num_iter=self.num_iter, 
            min_size=self.min_size
        )
        
        # Set number of clusters (excluding noise label -1)
        unique_labels = np.unique(self.labels_)
        # Labels are strings. we need to count unique non-noise labels
        self.n_clusters_ = len(unique_labels[unique_labels != -1])

        return self
    
    def fit_predict(self, X, y=None):
        """Fit the model and return cluster labels."""
        return self.fit(X, y).labels_
    
    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        return {
            'n_neighbors': self.n_neighbors,
            'max_iter': self.max_iter,
            'num_iter': self.num_iter,
            'min_size': self.min_size,
            'metric': self.metric,
            'normalize_features': self.normalize_features
        }
    
    def set_params(self, **params):
        """Set parameters for this estimator."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Invalid parameter {key}")
        return self
