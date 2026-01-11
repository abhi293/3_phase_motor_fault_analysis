"""
Multi-Layer Perceptron (MLP) Neural Network model implementation.
"""
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier


class MLPModel:
    """MLP Neural Network model wrapper."""
    
    def __init__(self, hidden_layer_sizes=(100, 50), activation='relu', 
                 solver='adam', alpha=0.0001, batch_size=32, 
                 learning_rate='constant', learning_rate_init=0.001,
                 max_iter=200, random_state=42, verbose=False,
                 early_stopping=True, validation_fraction=0.1):
        """
        Initialize MLP model.
        
        Args:
            hidden_layer_sizes: Tuple of hidden layer sizes
            activation: Activation function ('relu', 'tanh', 'logistic')
            solver: Solver for weight optimization ('adam', 'sgd', 'lbfgs')
            alpha: L2 penalty parameter
            batch_size: Size of minibatches for optimizers
            learning_rate: Learning rate schedule
            learning_rate_init: Initial learning rate
            max_iter: Maximum number of iterations/epochs
            random_state: Random seed
            verbose: Whether to print progress
            early_stopping: Whether to use early stopping
            validation_fraction: Fraction of training data for early stopping
        """
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.verbose = verbose
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            batch_size=batch_size if batch_size != 'auto' else 'auto',
            learning_rate=learning_rate,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            random_state=random_state,
            verbose=verbose,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train the MLP model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (used if early_stopping=True)
            y_val: Validation labels
            verbose: Verbosity level
            
        Returns:
            Training history with loss curves
        """
        if verbose:
            print(f"Training MLP Neural Network...")
            print(f"Architecture: {self.hidden_layer_sizes}")
            print(f"Activation: {self.activation}, Optimizer: {self.solver}")
        
        self.model.fit(X_train, y_train)
        
        # Extract training history
        history = {
            'loss': self.model.loss_curve_,
        }
        
        if self.early_stopping and hasattr(self.model, 'validation_scores_'):
            history['val_loss'] = [1 - score for score in self.model.validation_scores_]
        
        if verbose:
            train_score = self.model.score(X_train, y_train)
            print(f"Training accuracy: {train_score:.4f}")
            if X_val is not None:
                val_score = self.model.score(X_val, y_val)
                print(f"Validation accuracy: {val_score:.4f}")
            print(f"Number of iterations: {self.model.n_iter_}")
            print(f"Number of layers: {self.model.n_layers_}")
        
        return history
    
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
