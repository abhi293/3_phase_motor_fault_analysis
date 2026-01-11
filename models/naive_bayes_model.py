"""
Naive Bayes model implementation.
"""
import numpy as np
import joblib
from sklearn.naive_bayes import GaussianNB


class NaiveBayesModel:
    """Naive Bayes model wrapper."""
    
    def __init__(self, var_smoothing=1e-9):
        """
        Initialize Naive Bayes model.
        
        Args:
            var_smoothing: Portion of the largest variance added to variances for stability
        """
        self.var_smoothing = var_smoothing
        self.model = GaussianNB(var_smoothing=var_smoothing)
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train the Naive Bayes model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (not used for NB)
            y_val: Validation labels (not used for NB)
            verbose: Verbosity level
            
        Returns:
            Training history (None for Naive Bayes)
        """
        if verbose:
            print("Training Naive Bayes...")
        
        self.model.fit(X_train, y_train)
        
        if verbose:
            train_score = self.model.score(X_train, y_train)
            print(f"Training accuracy: {train_score:.4f}")
            if X_val is not None:
                val_score = self.model.score(X_val, y_val)
                print(f"Validation accuracy: {val_score:.4f}")
        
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
