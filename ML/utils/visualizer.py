"""
Visualization utilities for model comparison and evaluation.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
import pandas as pd


class Visualizer:
    """Visualization class for generating plots and charts."""
    
    def __init__(self, results_path):
        """
        Initialize visualizer.
        
        Args:
            results_path: Path to save visualization results
        """
        self.results_path = results_path
        
        # Set style for bold fonts
        plt.rcParams['font.weight'] = 'bold'
        plt.rcParams['axes.labelweight'] = 'bold'
        plt.rcParams['axes.titleweight'] = 'bold'
        plt.rcParams['font.size'] = 11
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10
        plt.rcParams['figure.titlesize'] = 16
        plt.rcParams['figure.titleweight'] = 'bold'
    
    def plot_model_comparison(self, results, save_name='model_comparison.png'):
        """
        Create individual bar charts comparing all models on each metric.
        
        Args:
            results: Dictionary of model results
            save_name: Filename to save plot (will be modified for each metric)
        """
        model_names = list(results.keys())
        metrics_to_plot = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        # Create individual plot for each metric
        for metric, label in zip(metrics_to_plot, metric_labels):
            fig, ax = plt.subplots(figsize=(12, 8))
            
            values = [results[name]['metrics'][metric] for name in model_names]
            
            bars = ax.bar(range(len(model_names)), values, color='skyblue', edgecolor='navy', linewidth=2.5)
            
            # Color the best performing model
            best_idx = np.argmax(values)
            bars[best_idx].set_color('gold')
            bars[best_idx].set_edgecolor('darkgoldenrod')
            bars[best_idx].set_linewidth(3)
            
            ax.set_xlabel('Models', fontweight='bold', fontsize=14)
            ax.set_ylabel(label, fontweight='bold', fontsize=14)
            ax.set_title(f'{label} Comparison Across All Models', fontweight='bold', fontsize=16)
            ax.set_xticks(range(len(model_names)))
            ax.set_xticklabels([name.replace('_', ' ').title() for name in model_names], 
                              rotation=45, ha='right', fontweight='bold', fontsize=11)
            ax.set_ylim([0, 1.08])
            ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1.5)
            
            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
            
            # Add best model annotation
            best_name = model_names[best_idx].replace('_', ' ').title()
            ax.text(0.02, 0.98, f'Best: {best_name} ({values[best_idx]:.4f})', 
                   transform=ax.transAxes, fontweight='bold', fontsize=12,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='gold', alpha=0.7))
            
            plt.tight_layout()
            filename = f'{label.lower().replace("-", "_")}_comparison.png'
            plt.savefig(os.path.join(self.results_path, filename), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved: {filename}")
    
    def plot_training_history(self, results, save_name='training_history.png'):
        """
        Plot training history for models that support it (e.g., MLP).
        
        Args:
            results: Dictionary of model results
            save_name: Filename to save plot
        """
        # Filter models with training history
        models_with_history = {
            name: res for name, res in results.items() 
            if res['history'] is not None and 'loss' in res['history']
        }
        
        if not models_with_history:
            print("No models with training history found. Skipping training history plot.")
            return
        
        n_models = len(models_with_history)
        fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6))
        
        if n_models == 1:
            axes = [axes]
        
        fig.suptitle('Training History', fontweight='bold', fontsize=18)
        
        for ax, (model_name, res) in zip(axes, models_with_history.items()):
            history = res['history']
            
            if 'loss' in history:
                epochs = range(1, len(history['loss']) + 1)
                ax.plot(epochs, history['loss'], 'b-', linewidth=2, label='Training Loss', marker='o')
                
                if 'val_loss' in history:
                    ax.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Validation Loss', marker='s')
                
                ax.set_xlabel('Epoch', fontweight='bold')
                ax.set_ylabel('Loss', fontweight='bold')
                ax.set_title(f'{model_name.replace("_", " ").title()}', fontweight='bold')
                ax.legend(prop={'weight': 'bold'})
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_name}")
    
    def plot_confusion_matrices(self, results, y_test, class_names, save_name='confusion_matrices.png'):
        """
        Plot individual confusion matrix for each model.
        
        Args:
            results: Dictionary of model results
            y_test: True test labels
            class_names: List of class names
            save_name: Filename to save plot (will be modified for each model)
        """
        for model_name, res in results.items():
            fig, ax = plt.subplots(figsize=(10, 8))
            cm = res['metrics']['test_confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=class_names, yticklabels=class_names,
                       cbar_kws={'label': 'Count'}, annot_kws={'fontweight': 'bold', 'fontsize': 11})
            
            ax.set_xlabel('Predicted Label', fontweight='bold', fontsize=14)
            ax.set_ylabel('True Label', fontweight='bold', fontsize=14)
            ax.set_title(f'Confusion Matrix - {model_name.replace("_", " ").title()}', 
                        fontweight='bold', fontsize=16)
            
            # Make tick labels bold
            ax.set_xticklabels(ax.get_xticklabels(), fontweight='bold', rotation=45, ha='right', fontsize=10)
            ax.set_yticklabels(ax.get_yticklabels(), fontweight='bold', rotation=0, fontsize=10)
            
            # Add accuracy text
            accuracy = res['metrics']['test_accuracy']
            ax.text(0.02, 0.98, f'Accuracy: {accuracy:.4f}', transform=ax.transAxes,
                   fontweight='bold', fontsize=12, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
            
            plt.tight_layout()
            filename = f'confusion_matrix_{model_name}.png'
            plt.savefig(os.path.join(self.results_path, filename), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved: {filename}")
    
    def plot_classification_reports(self, results, y_test, class_names, save_name='classification_reports.png'):
        """
        Plot classification report heatmaps for all models.
        
        Args:
            results: Dictionary of model results
            y_test: True test labels
            cindividual classification report heatmap for each model.
        
        Args:
            results: Dictionary of model results
            y_test: True test labels
            class_names: List of class names
            save_name: Filename to save plot (will be modified for each model)
        """
        from sklearn.metrics import precision_recall_fscore_support
        
        for model_name, res in results.items():
            fig, ax = plt.subplots(figsize=(12, 6))
            y_pred = res['predictions']['test']
            
            # Calculate per-class metrics
            precision, recall, f1, support = precision_recall_fscore_support(
                y_test, y_pred, labels=range(len(class_names)), zero_division=0
            )
            
            # Create dataframe
            report_df = pd.DataFrame({
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'Support': support
            }, index=class_names)
            
            # Plot heatmap
            sns.heatmap(report_df[['Precision', 'Recall', 'F1-Score']].T, 
                       annot=True, fmt='.3f', cmap='YlGnBu', ax=ax,
                       cbar_kws={'label': 'Score'}, annot_kws={'fontweight': 'bold', 'fontsize': 11})
            
            ax.set_xlabel('Fault Type', fontweight='bold', fontsize=14)
            ax.set_ylabel('Metric', fontweight='bold', fontsize=14)
            ax.set_title(f'Classification Report - {model_name.replace("_", " ").title()}', 
                        fontweight='bold', fontsize=16)
            ax.set_xticklabels(ax.get_xticklabels(), fontweight='bold', rotation=45, ha='right', fontsize=10)
            ax.set_yticklabels(ax.get_yticklabels(), fontweight='bold', rotation=0, fontsize=11)
            
            plt.tight_layout()
            filename = f'classification_report_{model_name}.png'
            plt.savefig(os.path.join(self.results_path, filename), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved: {filename}")
    
    def plot_roc_curves(self, results, y_test, X_test, n_classes, save_name='roc_curves.png'):
        """
        Plot ROC curves for all models (one-vs-rest for multiclass).
        
        Args:
            results: Dictionary of model results
            y_test: True test labels
            X_test: Test features
            n_classes: Number of classes
            save_name: Filename to save plot
        """
        from sklearn.preprocessing import label_binarize
        
        # Binarize labels for multiclass ROC
        y_test_bin = label_binarize(y_test, classes=range(n_classes))
        
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.set_title('ROC Curves (Macro-Average)', fontweight='bold', fontsize=16)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for (model_name, res), color in zip(results.items(), colors):
            model = res['model']
            
            # Get probability predictions
            if hasattr(model.model, 'predict_proba'):
                y_score = model.model.predict_proba(X_test)
            elif hasattr(model.model, 'decision_function'):
                y_score = model.model.decision_function(X_test)
            else:
                continue
            
            # Compute macro-average ROC curve
            fpr_list, tpr_list, roc_auc_list = [], [], []
            
            for i in range(n_classes):
                if y_score.ndim == 1:  # Binary or decision function
                    y_score_i = y_score
                else:
                    y_score_i = y_score[:, i]
                
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score_i)
                roc_auc = auc(fpr, tpr)
                fpr_list.append(fpr)
                tpr_list.append(tpr)
                roc_auc_list.append(roc_auc)
            
            # Compute macro-average
            mean_auc = np.mean(roc_auc_list)
            
            # Plot (using first class as representative)
            ax.plot(fpr_list[0], tpr_list[0], color=color, linewidth=2.5,
                   label=f'{model_name.replace("_", " ").title()} (AUC={mean_auc:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        ax.set_xlabel('False Positive Rate', fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontweight='bold')
        ax.legend(loc='lower right', prop={'weight': 'bold'})
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_name}")
    
    def plot_precision_recall_curves(self, results, y_test, X_test, n_classes, save_name='precision_recall_curves.png'):
        """
        Plot Precision-Recall curves for all models.
        
        Args:
            results: Dictionary of model results
            y_test: True test labels
            X_test: Test features
            n_classes: Number of classes
            save_name: Filename to save plot
        """
        from sklearn.preprocessing import label_binarize
        
        # Binarize labels
        y_test_bin = label_binarize(y_test, classes=range(n_classes))
        
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.set_title('Precision-Recall Curves (Macro-Average)', fontweight='bold', fontsize=16)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for (model_name, res), color in zip(results.items(), colors):
            model = res['model']
            
            # Get probability predictions
            if hasattr(model.model, 'predict_proba'):
                y_score = model.model.predict_proba(X_test)
            elif hasattr(model.model, 'decision_function'):
                y_score = model.model.decision_function(X_test)
            else:
                continue
            
            # Compute macro-average PR curve
            precision_list, recall_list, ap_list = [], [], []
            
            for i in range(n_classes):
                if y_score.ndim == 1:
                    y_score_i = y_score
                else:
                    y_score_i = y_score[:, i]
                
                precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_score_i)
                ap = average_precision_score(y_test_bin[:, i], y_score_i)
                precision_list.append(precision)
                recall_list.append(recall)
                ap_list.append(ap)
            
            # Compute macro-average
            mean_ap = np.mean(ap_list)
            
            # Plot (using first class as representative)
            ax.plot(recall_list[0], precision_list[0], color=color, linewidth=2.5,
                   label=f'{model_name.replace("_", " ").title()} (AP={mean_ap:.3f})')
        
        ax.set_xlabel('Recall', fontweight='bold')
        ax.set_ylabel('Precision', fontweight='bold')
        ax.legend(loc='best', prop={'weight': 'bold'})
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, save_name), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_name}")
