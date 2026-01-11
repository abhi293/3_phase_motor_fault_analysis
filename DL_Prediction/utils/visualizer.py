"""
Visualization for Future Fault Prediction Results

Generates comprehensive plots, graphs, and curves similar to ML classification work:
  - Confusion matrices (individual per model)
  - Classification reports (individual per model)
  - Metric comparison bar charts (accuracy, precision, recall, F1)
  - Performance vs prediction horizon curves
  - Training history curves (loss, accuracy)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class PredictionVisualizer:
    """
    Comprehensive visualization suite for temporal fault prediction.
    
    Maintains same visual output structure as ML classification work:
      - Individual graphs per model (not merged)
      - Bold fonts throughout
      - High DPI (300) for publication quality
      - CSV exports for all metrics
    """
    
    def __init__(self, output_dir='results', bold_fonts=True, dpi=300):
        """
        Initialize visualizer.
        
        Args:
            output_dir: directory to save plots and CSV files
            bold_fonts: use bold fonts throughout (default: True)
            dpi: image resolution (default: 300)
        """
        self.output_dir = output_dir
        self.dpi = dpi
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Configure font weights
        if bold_fonts:
            plt.rcParams['font.weight'] = 'bold'
            plt.rcParams['axes.labelweight'] = 'bold'
            plt.rcParams['axes.titleweight'] = 'bold'
            plt.rcParams['xtick.labelsize'] = 10
            plt.rcParams['ytick.labelsize'] = 10
            self.font_weight = 'bold'
        else:
            self.font_weight = 'normal'
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names, model_name, set_name='Test'):
        """
        Plot confusion matrix for a single model (individual file).
        
        Args:
            y_true: true labels
            y_pred: predicted labels
            class_names: list of fault class names
            model_name: name of the model
            set_name: dataset name ('Train', 'Val', 'Test')
        
        Returns:
            Path to saved plot
        """
        # Define all possible labels
        n_classes = len(class_names)
        all_labels = list(range(n_classes))
        
        cm = confusion_matrix(y_true, y_pred, labels=all_labels)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names,
                    ax=ax, cbar_kws={'label': 'Count'})
        
        ax.set_xlabel('Predicted Fault Class', fontweight=self.font_weight, fontsize=12)
        ax.set_ylabel('True Fault Class', fontweight=self.font_weight, fontsize=12)
        ax.set_title(f'Confusion Matrix - {model_name} ({set_name} Set)\nFuture Fault Prediction (Δ steps ahead)',
                     fontweight=self.font_weight, fontsize=14, pad=20)
        
        # Rotate labels for readability
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontweight=self.font_weight)
        plt.setp(ax.get_yticklabels(), rotation=0, fontweight=self.font_weight)
        
        plt.tight_layout()
        
        # Save
        filename = f'confusion_matrix_{model_name.lower().replace(" ", "_")}_{set_name.lower()}.png'
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Saved confusion matrix: {filename}")
        return filepath
    
    def plot_classification_report(self, y_true, y_pred, class_names, model_name, set_name='Test'):
        """
        Plot classification report as heatmap (individual file per model).
        
        Args:
            y_true: true labels
            y_pred: predicted labels
            class_names: list of fault class names
            model_name: name of the model
            set_name: dataset name
        
        Returns:
            Path to saved plot
        """
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        # Define all possible labels
        n_classes = len(class_names)
        all_labels = list(range(n_classes))
        
        # Compute per-class metrics
        precision = precision_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
        recall = recall_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
        
        # Create DataFrame
        metrics_df = pd.DataFrame({
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        }, index=class_names)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot heatmap
        sns.heatmap(metrics_df.T, annot=True, fmt='.3f', cmap='RdYlGn', 
                    vmin=0, vmax=1, ax=ax, cbar_kws={'label': 'Score'})
        
        ax.set_xlabel('Fault Class', fontweight=self.font_weight, fontsize=12)
        ax.set_ylabel('Metric', fontweight=self.font_weight, fontsize=12)
        ax.set_title(f'Classification Report - {model_name} ({set_name} Set)\nPer-Class Performance',
                     fontweight=self.font_weight, fontsize=14, pad=20)
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontweight=self.font_weight)
        plt.setp(ax.get_yticklabels(), rotation=0, fontweight=self.font_weight)
        
        plt.tight_layout()
        
        # Save
        filename = f'classification_report_{model_name.lower().replace(" ", "_")}_{set_name.lower()}.png'
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Saved classification report: {filename}")
        return filepath
    
    def plot_model_comparison(self, results_dict, metric='accuracy', set_name='Test'):
        """
        Plot comparison bar chart for a specific metric across all models.
        Individual file (not merged with other metrics).
        
        Args:
            results_dict: dict mapping model_name to evaluation results
            metric: metric to compare ('accuracy', 'f1_macro', etc.)
            set_name: dataset name
        
        Returns:
            Path to saved plot
        """
        model_names = list(results_dict.keys())
        values = [results_dict[name][metric] * 100 for name in model_names]
        
        # Sort by value
        sorted_pairs = sorted(zip(model_names, values), key=lambda x: x[1], reverse=True)
        model_names, values = zip(*sorted_pairs)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Create bar chart
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(model_names)))
        bars = ax.bar(range(len(model_names)), values, color=colors, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}%',
                   ha='center', va='bottom', fontweight=self.font_weight, fontsize=10)
        
        # Labels and title
        metric_display = metric.replace('_', ' ').title()
        ax.set_xlabel('Model', fontweight=self.font_weight, fontsize=12)
        ax.set_ylabel(f'{metric_display} (%)', fontweight=self.font_weight, fontsize=12)
        ax.set_title(f'Model Comparison - {metric_display} ({set_name} Set)\nFuture Fault Prediction',
                     fontweight=self.font_weight, fontsize=14, pad=20)
        
        ax.set_xticks(range(len(model_names)))
        ax.set_xticklabels(model_names, rotation=45, ha='right', fontweight=self.font_weight)
        ax.set_ylim([0, 105])
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        filename = f'model_comparison_{metric}_{set_name.lower()}.png'
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Saved {metric} comparison: {filename}")
        return filepath
    
    def plot_all_model_comparisons(self, results_dict, set_name='Test'):
        """
        Generate individual comparison plots for each metric.
        
        Args:
            results_dict: dict mapping model_name to evaluation results
            set_name: dataset name
        
        Returns:
            List of saved file paths
        """
        print(f"\n[Visualization] Creating model comparison charts...")
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        filepaths = []
        
        for metric in metrics:
            filepath = self.plot_model_comparison(results_dict, metric, set_name)
            filepaths.append(filepath)
        
        return filepaths
    
    def plot_horizon_analysis(self, horizon_results, model_name):
        """
        Plot performance vs prediction horizon curve.
        
        Shows how prediction accuracy degrades as we predict further ahead.
        
        Args:
            horizon_results: list of dicts with keys ['horizon', 'accuracy', 'f1_macro']
            model_name: name of the model
        
        Returns:
            Path to saved plot
        """
        horizons = [r['horizon'] for r in horizon_results]
        accuracies = [r['accuracy'] * 100 for r in horizon_results]
        f1_scores = [r['f1_macro'] * 100 for r in horizon_results]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot lines
        ax.plot(horizons, accuracies, marker='o', linewidth=2, markersize=8, 
                label='Accuracy', color='#2E86AB')
        ax.plot(horizons, f1_scores, marker='s', linewidth=2, markersize=8,
                label='F1-Score (Macro)', color='#A23B72')
        
        # Labels and title
        ax.set_xlabel('Prediction Horizon Δ (steps ahead)', fontweight=self.font_weight, fontsize=12)
        ax.set_ylabel('Performance (%)', fontweight=self.font_weight, fontsize=12)
        ax.set_title(f'Performance vs Prediction Horizon - {model_name}\nHow Early Can Faults Be Predicted?',
                     fontweight=self.font_weight, fontsize=14, pad=20)
        
        ax.legend(loc='best', fontsize=10, frameon=True, shadow=True)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        
        # Add value labels
        for i, (h, a, f) in enumerate(zip(horizons, accuracies, f1_scores)):
            ax.text(h, a+2, f'{a:.1f}%', ha='center', fontweight=self.font_weight, fontsize=9)
            ax.text(h, f-3, f'{f:.1f}%', ha='center', fontweight=self.font_weight, fontsize=9)
        
        plt.tight_layout()
        
        # Save
        filename = f'horizon_analysis_{model_name.lower().replace(" ", "_")}.png'
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Saved horizon analysis: {filename}")
        return filepath
    
    def plot_training_history(self, history, model_name):
        """
        Plot training history curves (loss and accuracy).
        
        Args:
            history: training history dict with keys like 'loss', 'val_loss', 'accuracy', 'val_accuracy'
            model_name: name of the model
        
        Returns:
            Path to saved plot
        """
        # Create figure with 2 subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot loss
        if 'loss' in history:
            ax1.plot(history['loss'], linewidth=2, label='Training Loss', color='#E63946')
        if 'val_loss' in history:
            ax1.plot(history['val_loss'], linewidth=2, label='Validation Loss', color='#457B9D')
        
        ax1.set_xlabel('Epoch', fontweight=self.font_weight, fontsize=12)
        ax1.set_ylabel('Loss', fontweight=self.font_weight, fontsize=12)
        ax1.set_title(f'Training Loss - {model_name}', fontweight=self.font_weight, fontsize=14)
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Plot accuracy
        if 'accuracy' in history:
            ax2.plot(history['accuracy'], linewidth=2, label='Training Accuracy', color='#06BA00')
        if 'val_accuracy' in history:
            ax2.plot(history['val_accuracy'], linewidth=2, label='Validation Accuracy', color='#F77F00')
        
        ax2.set_xlabel('Epoch', fontweight=self.font_weight, fontsize=12)
        ax2.set_ylabel('Accuracy', fontweight=self.font_weight, fontsize=12)
        ax2.set_title(f'Training Accuracy - {model_name}', fontweight=self.font_weight, fontsize=14)
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        filename = f'training_history_{model_name.lower().replace(" ", "_")}.png'
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Saved training history: {filename}")
        return filepath
    
    def save_results_csv(self, results_dict, filename='prediction_results_summary.csv'):
        """
        Save all model results to CSV file.
        
        Args:
            results_dict: dict mapping model_name to evaluation results
            filename: output CSV filename
        
        Returns:
            Path to saved CSV
        """
        rows = []
        for model_name, results in results_dict.items():
            row = {
                'Model': model_name,
                'Accuracy': results['accuracy'] * 100,
                'Precision (Macro)': results['precision_macro'] * 100,
                'Recall (Macro)': results['recall_macro'] * 100,
                'F1-Score (Macro)': results['f1_macro'] * 100,
                'F1-Score (Weighted)': results['f1_weighted'] * 100,
                'Samples': results['n_samples']
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        df = df.sort_values('F1-Score (Macro)', ascending=False)
        
        filepath = os.path.join(self.output_dir, filename)
        df.to_csv(filepath, index=False, float_format='%.2f')
        
        print(f"   ✓ Saved results CSV: {filename}")
        return filepath
    
    def generate_full_report(self, results_dict, data_info, model_configs=None):
        """
        Generate comprehensive visualization report for all models.
        
        Similar to ML classification work:
          - Individual confusion matrices per model
          - Individual classification reports per model
          - Metric comparison bar charts (separate files)
          - Results summary CSV
        
        Args:
            results_dict: dict with keys:
                - 'train': dict mapping model_name to train results
                - 'val': dict mapping model_name to val results  
                - 'test': dict mapping model_name to test results
                - 'y_true_test': true labels for test set
                - 'predictions': dict mapping model_name to predictions
            data_info: dataset information dict
            model_configs: optional model configuration details
        
        Returns:
            Dictionary with all generated file paths
        """
        print(f"\n{'='*80}")
        print("GENERATING COMPREHENSIVE VISUALIZATION REPORT")
        print(f"{'='*80}")
        
        outputs = {
            'confusion_matrices': [],
            'classification_reports': [],
            'comparisons': [],
            'csv_files': []
        }
        
        # 1. Individual confusion matrices per model
        print(f"\n[1/4] Creating confusion matrices...")
        for model_name in results_dict['test'].keys():
            y_pred = results_dict['predictions'][model_name]
            filepath = self.plot_confusion_matrix(
                results_dict['y_true_test'],
                y_pred,
                data_info['class_names'],
                model_name,
                'Test'
            )
            outputs['confusion_matrices'].append(filepath)
        
        # 2. Individual classification reports per model
        print(f"\n[2/4] Creating classification reports...")
        for model_name in results_dict['test'].keys():
            y_pred = results_dict['predictions'][model_name]
            filepath = self.plot_classification_report(
                results_dict['y_true_test'],
                y_pred,
                data_info['class_names'],
                model_name,
                'Test'
            )
            outputs['classification_reports'].append(filepath)
        
        # 3. Model comparison charts (separate files for each metric)
        print(f"\n[3/4] Creating model comparison charts...")
        comparison_paths = self.plot_all_model_comparisons(results_dict['test'], 'Test')
        outputs['comparisons'].extend(comparison_paths)
        
        # 4. Save CSV summary
        print(f"\n[4/4] Saving results CSV...")
        csv_path = self.save_results_csv(results_dict['test'])
        outputs['csv_files'].append(csv_path)
        
        print(f"\n{'='*80}")
        print("✓ VISUALIZATION REPORT COMPLETE")
        print(f"{'='*80}")
        print(f"Total files generated: {sum(len(v) for v in outputs.values())}")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*80}\n")
        
        return outputs
