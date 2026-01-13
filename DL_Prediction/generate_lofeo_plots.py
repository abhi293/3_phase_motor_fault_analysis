"""
Generate plots for existing LOFEO results

This script reads the CSV results from a previous LOFEO run and generates
all the visualizations that were missing.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils.visualizer import PredictionVisualizer

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def generate_plots_for_run(run_dir):
    """Generate all plots for a LOFEO run."""
    
    print(f"\n{'='*80}")
    print(f"GENERATING PLOTS FOR: {run_dir}")
    print(f"{'='*80}\n")
    
    # Load data
    summary_file = os.path.join(run_dir, 'lofeo_summary.csv')
    if not os.path.exists(summary_file):
        print(f"ERROR: {summary_file} not found!")
        return
    
    summary_df = pd.read_csv(summary_file)
    model_names = summary_df['model'].tolist()
    n_folds = int(summary_df['n_folds'].iloc[0])
    
    # Load fold results
    all_fold_results = {}
    folds_info = []
    
    for model_name in model_names:
        fold_file = os.path.join(run_dir, f'fold_results_{model_name.lower()}.csv')
        if os.path.exists(fold_file):
            fold_df = pd.read_csv(fold_file)
            all_fold_results[model_name] = fold_df.to_dict('records')
            
            # Extract fold info (only once)
            if not folds_info:
                for _, row in fold_df.iterrows():
                    folds_info.append({
                        'fold_id': int(row['fold_id']),
                        'test_event_id': int(row['test_event_id']),
                        'test_fault_type': row['test_fault_type']
                    })
    
    print(f"Found {len(model_names)} models with {n_folds} folds each")
    print(f"Models: {model_names}\n")
    
    # Initialize visualizer
    visualizer = PredictionVisualizer(output_dir=run_dir)
    
    # 1. Model comparison across folds
    print("  [1/6] Creating model comparison charts...")
    comparison_data = {}
    for model_name in model_names:
        comparison_data[model_name] = {
            'accuracy': summary_df[summary_df['model'] == model_name]['mean_accuracy'].values[0],
            'precision_macro': summary_df[summary_df['model'] == model_name]['mean_f1_macro'].values[0],
            'recall_macro': summary_df[summary_df['model'] == model_name]['mean_f1_macro'].values[0],
            'f1_macro': summary_df[summary_df['model'] == model_name]['mean_f1_macro'].values[0],
            'f1_weighted': summary_df[summary_df['model'] == model_name]['mean_f1_weighted'].values[0]
        }
    visualizer.plot_all_model_comparisons(comparison_data, set_name='LOFEO CV')
    
    # 2. Per-fold performance curves
    print("  [2/6] Creating per-fold performance curves...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('LOFEO Cross-Validation: Per-Fold Performance', fontsize=16, fontweight='bold')
    
    for model_name in model_names:
        fold_results = all_fold_results[model_name]
        fold_ids = [r['fold_id'] + 1 for r in fold_results]
        accuracies = [r['accuracy'] for r in fold_results]
        f1_macros = [r['f1_macro'] for r in fold_results]
        f1_weighteds = [r['f1_weighted'] for r in fold_results]
        
        axes[0, 0].plot(fold_ids, accuracies, marker='o', label=model_name, linewidth=2)
        axes[0, 1].plot(fold_ids, f1_macros, marker='s', label=model_name, linewidth=2)
        axes[1, 0].plot(fold_ids, f1_weighteds, marker='^', label=model_name, linewidth=2)
    
    axes[0, 0].set_xlabel('Fold Number', fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy', fontweight='bold')
    axes[0, 0].set_title('Accuracy per Fold', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Fold Number', fontweight='bold')
    axes[0, 1].set_ylabel('F1-Score (Macro)', fontweight='bold')
    axes[0, 1].set_title('F1-Macro per Fold', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Fold Number', fontweight='bold')
    axes[1, 0].set_ylabel('F1-Score (Weighted)', fontweight='bold')
    axes[1, 0].set_title('F1-Weighted per Fold', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Fold event info
    axes[1, 1].axis('off')
    fold_info = "Fold Information:\n\n"
    for fold in folds_info:
        fold_info += f"Fold {fold['fold_id']+1}: Event #{fold['test_event_id']} ({fold['test_fault_type']})\n"
    axes[1, 1].text(0.1, 0.9, fold_info, transform=axes[1, 1].transAxes,
                    fontsize=10, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'lofeo_perfold_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Mean ± Std error bars
    print("  [3/6] Creating error bar charts...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('LOFEO Cross-Validation: Mean ± Std Performance', fontsize=16, fontweight='bold')
    
    x_pos = np.arange(len(model_names))
    width = 0.6
    
    for i, (metric, title) in enumerate([('accuracy', 'Accuracy'), 
                                         ('f1_macro', 'F1-Macro'), 
                                         ('f1_weighted', 'F1-Weighted')]):
        means = [summary_df[summary_df['model'] == m][f'mean_{metric}'].values[0] for m in model_names]
        stds = [summary_df[summary_df['model'] == m][f'std_{metric}'].values[0] for m in model_names]
        
        axes[i].bar(x_pos, means, width, yerr=stds, capsize=10, alpha=0.7)
        axes[i].set_xlabel('Model', fontweight='bold')
        axes[i].set_ylabel(title, fontweight='bold')
        axes[i].set_title(f'{title} (Mean ± Std)', fontweight='bold')
        axes[i].set_xticks(x_pos)
        axes[i].set_xticklabels(model_names, rotation=45)
        axes[i].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for j, (mean, std) in enumerate(zip(means, stds)):
            axes[i].text(j, mean + std + 0.02, f'{mean:.2f}±{std:.2f}',
                        ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'lofeo_mean_std_performance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Box plots
    print("  [4/6] Creating box plots...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('LOFEO Cross-Validation: Performance Distribution', fontsize=16, fontweight='bold')
    
    for i, (metric, title) in enumerate([('accuracy', 'Accuracy'),
                                         ('f1_macro', 'F1-Macro'),
                                         ('f1_weighted', 'F1-Weighted')]):
        data_for_box = []
        for model_name in model_names:
            fold_results = all_fold_results[model_name]
            values = [r[metric] for r in fold_results]
            data_for_box.append(values)
        
        bp = axes[i].boxplot(data_for_box, labels=model_names, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        
        axes[i].set_xlabel('Model', fontweight='bold')
        axes[i].set_ylabel(title, fontweight='bold')
        axes[i].set_title(f'{title} Distribution Across Folds', fontweight='bold')
        axes[i].grid(True, alpha=0.3, axis='y')
        axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'lofeo_boxplots.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Heatmaps
    print("  [5/6] Creating performance heatmaps...")
    for model_name in model_names:
        fold_results = all_fold_results[model_name]
        fold_ids = [f"Fold {r['fold_id'] + 1}" for r in fold_results]
        
        heatmap_data = {
            'Accuracy': [r['accuracy'] for r in fold_results],
            'Precision': [r['precision_macro'] for r in fold_results],
            'Recall': [r['recall_macro'] for r in fold_results],
            'F1-Macro': [r['f1_macro'] for r in fold_results],
            'F1-Weighted': [r['f1_weighted'] for r in fold_results]
        }
        
        df_heatmap = pd.DataFrame(heatmap_data, index=fold_ids)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df_heatmap.T, annot=True, fmt='.3f', cmap='YlOrRd', 
                    cbar_kws={'label': 'Score'}, linewidths=0.5, ax=ax)
        ax.set_title(f'{model_name}: Performance Across Folds', fontsize=14, fontweight='bold')
        ax.set_xlabel('Fold', fontweight='bold')
        ax.set_ylabel('Metric', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, f'lofeo_heatmap_{model_name.lower()}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    # 6. Summary table
    print("  [6/6] Creating summary table visualization...")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = []
    for model_name in model_names:
        row = summary_df[summary_df['model'] == model_name].iloc[0]
        table_data.append([
            model_name,
            f"{row['mean_accuracy']:.3f} ± {row['std_accuracy']:.3f}",
            f"{row['mean_f1_macro']:.3f} ± {row['std_f1_macro']:.3f}",
            f"{row['mean_f1_weighted']:.3f} ± {row['std_f1_weighted']:.3f}",
            int(row['n_folds'])
        ])
    
    table = ax.table(cellText=table_data,
                    colLabels=['Model', 'Accuracy', 'F1-Macro', 'F1-Weighted', 'Folds'],
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.15, 0.25, 0.25, 0.25, 0.1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(5):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style cells
    for i in range(1, len(table_data) + 1):
        for j in range(5):
            table[(i, j)].set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')
    
    plt.title('LOFEO Cross-Validation Summary', fontsize=14, fontweight='bold', pad=20)
    plt.savefig(os.path.join(run_dir, 'lofeo_summary_table.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Generated all 6 visualization types!")
    print(f"  → Saved to: {run_dir}")


if __name__ == '__main__':
    # Find latest run
    results_dir = 'results_lofeo'
    
    if not os.path.exists(results_dir):
        print(f"ERROR: {results_dir} not found!")
        sys.exit(1)
    
    runs = [d for d in os.listdir(results_dir) if d.startswith('run_')]
    if not runs:
        print(f"ERROR: No runs found in {results_dir}")
        sys.exit(1)
    
    latest_run = sorted(runs)[-1]
    run_path = os.path.join(results_dir, latest_run)
    
    print(f"\nLatest run: {latest_run}")
    generate_plots_for_run(run_path)
    
    print(f"\n{'='*80}")
    print("DONE!")
    print(f"{'='*80}\n")
