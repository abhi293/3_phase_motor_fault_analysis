"""
Logistic Regression model implementation.
"""
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression


class LogisticRegressionModel:
    """Logistic Regression model wrapper."""
    
    def __init__(self, penalty='l2', C=1.0, solver='lbfgs', max_iter=1000, 
                 multi_class='auto', random_state=42):
        """
        Initialize Logistic Regression model.
        
        Args:
            penalty: Regularization penalty ('l1', 'l2', 'elasticnet', 'none')
            C: Inverse of regularization strength
            solver: Algorithm to use in optimization
            max_iter: Maximum number of iterations
            multi_class: Strategy for multi-class classification
            random_state: Random seed
        """
        self.penalty = penalty
        self.C = C
        self.solver = solver
        self.max_iter = max_iter
        self.multi_class = multi_class
        self.random_state = random_state
        
        self.model = LogisticRegression(
            penalty=penalty,
            C=C,
            solver=solver,
            max_iter=max_iter,
            multi_class=multi_class,
            random_state=random_state
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train the Logistic Regression model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            verbose: Verbosity level
            
        Returns:
            Training history (None for Logistic Regression)
        """
        if verbose:
            print("Training Logistic Regression...")
        
        self.model.fit(X_train, y_train)
        
        if verbose:
            train_score = self.model.score(X_train, y_train)
            print(f"Training accuracy: {train_score:.4f}")
            if X_val is not None:
                val_score = self.model.score(X_val, y_val)
                print(f"Validation accuracy: {val_score:.4f}")
            print(f"Number of iterations: {self.model.n_iter_}")
        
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
