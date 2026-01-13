"""
Support Vector Machine (SVM) model implementation.
"""
import numpy as np
import joblib
from sklearn.svm import SVC


class SVMModel:
    """SVM model wrapper."""
    
    def __init__(self, C=1.0, kernel='rbf', degree=3, gamma='scale', 
                 random_state=42, probability=True):
        """
        Initialize SVM model.
        
        Args:
            C: Regularization parameter
            kernel: Kernel type ('linear', 'poly', 'rbf', 'sigmoid')
            degree: Degree of polynomial kernel
            gamma: Kernel coefficient
            random_state: Random seed
            probability: Enable probability estimates
        """
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.random_state = random_state
        self.probability = probability
        
        self.model = SVC(
            C=C,
            kernel=kernel,
            degree=degree,
            gamma=gamma,
            random_state=random_state,
            probability=probability
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train the SVM model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            verbose: Verbosity level
            
        Returns:
            Training history (None for SVM)
        """
        if verbose:
            print(f"Training SVM with {self.kernel} kernel...")
        
        self.model.fit(X_train, y_train)
        
        if verbose:
            train_score = self.model.score(X_train, y_train)
            print(f"Training accuracy: {train_score:.4f}")
            if X_val is not None:
                val_score = self.model.score(X_val, y_val)
                print(f"Validation accuracy: {val_score:.4f}")
            print(f"Number of support vectors: {self.model.n_support_}")
        
        return None
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        if self.probability:
            return self.model.predict_proba(X)
        else:
            raise AttributeError("Probability estimates not enabled. Set probability=True.")
    
    def save(self, filepath):
        """Save model to file."""
        joblib.dump(self.model, filepath)
    
    def load(self, filepath):
        """Load model from file."""
        self.model = joblib.load(filepath)
