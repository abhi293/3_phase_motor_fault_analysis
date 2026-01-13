"""
Model evaluation utilities.
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error
)


class Evaluator:
    """Evaluation class for model performance metrics."""
    
    def __init__(self, class_names):
        """
        Initialize evaluator.
        
        Args:
            class_names: List of class names
        """
        self.class_names = class_names
        self.num_classes = len(class_names)
    
    def evaluate(self, y_train, y_train_pred, y_val, y_val_pred, y_test, y_test_pred, model_name='model'):
        """
        Evaluate model predictions on train, validation, and test sets.
        
        Args:
            y_train, y_val, y_test: True labels
            y_train_pred, y_val_pred, y_test_pred: Predicted labels
            model_name: Name of the model
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Calculate metrics for each set
        for prefix, y_true, y_pred in [
            ('train', y_train, y_train_pred),
            ('val', y_val, y_val_pred),
            ('test', y_test, y_test_pred)
        ]:
            metrics[f'{prefix}_accuracy'] = accuracy_score(y_true, y_pred)
            metrics[f'{prefix}_precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics[f'{prefix}_recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics[f'{prefix}_f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics[f'{prefix}_mae'] = mean_absolute_error(y_true, y_pred)
            
            # Confusion matrix
            metrics[f'{prefix}_confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return metrics
