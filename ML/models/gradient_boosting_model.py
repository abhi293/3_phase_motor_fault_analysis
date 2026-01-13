"""
Gradient Boosting model implementation.
"""
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier


class GradientBoostingModel:
    """Gradient Boosting model wrapper."""
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_split=2, min_samples_leaf=1, subsample=1.0,
                 random_state=42):
        """
        Initialize Gradient Boosting model.
        
        Args:
            n_estimators: Number of boosting stages
            learning_rate: Learning rate (shrinks contribution of each tree)
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples to split a node
            min_samples_leaf: Minimum samples at leaf node
            subsample: Fraction of samples used for fitting trees
            random_state: Random seed
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state
        
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            subsample=subsample,
            random_state=random_state
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train the Gradient Boosting model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            verbose: Verbosity level
            
        Returns:
            Training history (None for basic GB)
        """
        if verbose:
            print(f"Training Gradient Boosting with {self.n_estimators} estimators...")
        
        self.model.fit(X_train, y_train)
        
        if verbose:
            train_score = self.model.score(X_train, y_train)
            print(f"Training accuracy: {train_score:.4f}")
            if X_val is not None:
                val_score = self.model.score(X_val, y_val)
                print(f"Validation accuracy: {val_score:.4f}")
            
            # Feature importance
            feature_imp = self.model.feature_importances_
            print(f"Feature importances: {feature_imp}")
        
        return None
    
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
