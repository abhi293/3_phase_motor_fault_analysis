"""
Random Forest model implementation.
"""
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier


class RandomForestModel:
    """Random Forest model wrapper."""
    
    def __init__(self, n_estimators=100, criterion='gini', max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, max_features='sqrt',
                 random_state=42, n_jobs=-1):
        """
        Initialize Random Forest model.
        
        Args:
            n_estimators: Number of trees in the forest
            criterion: Function to measure split quality
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples to split a node
            min_samples_leaf: Minimum samples at leaf node
            max_features: Number of features to consider for best split
            random_state: Random seed
            n_jobs: Number of parallel jobs (-1 uses all processors)
        """
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=n_jobs
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train the Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            verbose: Verbosity level
            
        Returns:
            Training history (None for Random Forest)
        """
        if verbose:
            print(f"Training Random Forest with {self.n_estimators} trees...")
        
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
