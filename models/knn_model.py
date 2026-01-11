"""
K-Nearest Neighbors (KNN) model implementation.
"""
import numpy as np
import joblib
from sklearn.neighbors import KNeighborsClassifier


class KNNModel:
    """KNN model wrapper."""
    
    def __init__(self, n_neighbors=5, weights='uniform', metric='minkowski', p=2):
        """
        Initialize KNN model.
        
        Args:
            n_neighbors: Number of neighbors to use
            weights: Weight function ('uniform' or 'distance')
            metric: Distance metric
            p: Power parameter for Minkowski metric
        """
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.p = p
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            p=p
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train the KNN model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (not used for KNN)
            y_val: Validation labels (not used for KNN)
            verbose: Verbosity level
            
        Returns:
            Training history (None for KNN)
        """
        if verbose:
            print(f"Training KNN with {self.n_neighbors} neighbors...")
        
        self.model.fit(X_train, y_train)
        
        if verbose:
            train_score = self.model.score(X_train, y_train)
            print(f"Training accuracy: {train_score:.4f}")
            if X_val is not None:
                val_score = self.model.score(X_val, y_val)
                print(f"Validation accuracy: {val_score:.4f}")
        
        return None  # KNN doesn't have training history
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        return self.model.predict_proba(X)
    
    def save(self, filepath):
        """Save model to file."""
        joblib.dump(self.model, filepath)
    
    def load(self, filepath):
        """Load model from file."""
        self.model = joblib.load(filepath)
