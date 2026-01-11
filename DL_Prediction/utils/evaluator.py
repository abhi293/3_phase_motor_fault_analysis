"""
Model Evaluation for Future Fault Prediction

Evaluates temporal prediction models with focus on:
  - How early can faults be predicted? (horizon analysis)
  - Prediction accuracy across different fault classes
  - Performance degradation as prediction horizon increases
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')


class PredictionEvaluator:
    """
    Comprehensive evaluation for temporal fault prediction models.
    
    Key metrics:
        - Overall accuracy
        - Per-class precision, recall, F1
        - Macro-averaged F1 (very important for imbalanced classes)
        - Confusion matrix
        - Performance vs prediction horizon
    """
    
    def __init__(self, class_names):
        """
        Initialize evaluator.
        
        Args:
            class_names: list of fault class names (from label encoder)
        """
        self.class_names = class_names
        self.n_classes = len(class_names)
    
    def evaluate(self, y_true, y_pred, y_pred_proba=None, set_name='Test'):
        """
        Compute all evaluation metrics.
        
        Args:
            y_true: true fault labels (N,)
            y_pred: predicted fault labels (N,)
            y_pred_proba: prediction probabilities (N, n_classes) - optional
            set_name: name of dataset ('Train', 'Val', 'Test')
            
        Returns:
            Dictionary with all metrics
        """
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Define all possible labels
        all_labels = list(range(self.n_classes))
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=all_labels)
        
        # Classification report
        report = classification_report(
            y_true, y_pred,
            labels=all_labels,
            target_names=self.class_names,
            zero_division=0
        )
        
        # Per-class accuracy
        per_class_accuracy = cm.diagonal() / cm.sum(axis=1).clip(min=1)
        
        results = {
            'set_name': set_name,
            'accuracy': accuracy,
            'precision_macro': precision,
            'recall_macro': recall,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'per_class_accuracy': per_class_accuracy,
            'confusion_matrix': cm,
            'classification_report': report,
            'n_samples': len(y_true)
        }
        
        # Print summary
        self._print_results(results)
        
        return results
    
    def _print_results(self, results):
        """Print formatted evaluation results."""
        print(f"\n{'='*80}")
        print(f"{results['set_name'].upper()} SET EVALUATION - FUTURE FAULT PREDICTION")
        print(f"{'='*80}")
        print(f"Number of samples: {results['n_samples']}")
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:        {results['accuracy']*100:6.2f}%")
        print(f"  Precision (macro): {results['precision_macro']*100:6.2f}%")
        print(f"  Recall (macro):    {results['recall_macro']*100:6.2f}%")
        print(f"  F1-Score (macro):  {results['f1_macro']*100:6.2f}% ⭐")
        print(f"  F1-Score (weighted): {results['f1_weighted']*100:6.2f}%")
        
        print(f"\nPer-Class Performance:")
        print(f"{'Class':<30} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Accuracy':>10}")
        print(f"{'-'*80}")
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name:<30} "
                  f"{results['precision_per_class'][i]*100:9.2f}% "
                  f"{results['recall_per_class'][i]*100:9.2f}% "
                  f"{results['f1_per_class'][i]*100:9.2f}% "
                  f"{results['per_class_accuracy'][i]*100:9.2f}%")
        
        print(f"\nClassification Report:")
        print(results['classification_report'])
        print(f"{'='*80}\n")
    
    def compare_horizons(self, results_dict):
        """
        Compare performance across different prediction horizons.
        
        Args:
            results_dict: dict mapping horizon (Δ) to evaluation results
                          e.g., {5: results_5, 10: results_10, 20: results_20}
        
        Returns:
            Comparison summary
        """
        print(f"\n{'='*80}")
        print("PREDICTION HORIZON ANALYSIS")
        print(f"{'='*80}")
        print("How does prediction accuracy degrade as we predict further into the future?")
        print(f"\n{'Horizon (Δ)':<15} {'Accuracy':>12} {'F1-Macro':>12} {'F1-Weighted':>12}")
        print(f"{'-'*80}")
        
        horizons = sorted(results_dict.keys())
        comparison = []
        
        for horizon in horizons:
            res = results_dict[horizon]
            print(f"{horizon:<15} "
                  f"{res['accuracy']*100:11.2f}% "
                  f"{res['f1_macro']*100:11.2f}% "
                  f"{res['f1_weighted']*100:11.2f}%")
            
            comparison.append({
                'horizon': horizon,
                'accuracy': res['accuracy'],
                'f1_macro': res['f1_macro'],
                'f1_weighted': res['f1_weighted']
            })
        
        print(f"{'='*80}\n")
        
        return comparison


def evaluate_model(model, X, y, class_names, set_name='Test'):
    """
    Convenience function for evaluating a single model.
    
    Args:
        model: trained model with predict() method
        X: input sequences (N, W, 3)
        y: true labels (N,)
        class_names: list of fault class names
        set_name: dataset name
        
    Returns:
        Evaluation results dictionary
    """
    evaluator = PredictionEvaluator(class_names)
    
    # Get predictions
    y_pred = model.predict(X)
    if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
        # Model returns probabilities
        y_pred_proba = y_pred
        y_pred = np.argmax(y_pred, axis=1)
    else:
        y_pred_proba = None
    
    # Evaluate
    results = evaluator.evaluate(y, y_pred, y_pred_proba, set_name)
    
    return results
