"""
Main Script for LOFEO Cross-Validation - True Deployment Evaluation

This script implements Leave-One-Fault-Event-Out (LOFEO) cross-validation
to properly evaluate temporal fault prediction under realistic deployment conditions.

Key Advantages:
  ✅ No temporal leakage (entire fault events held out)
  ✅ True out-of-sample prediction (model never sees test event)
  ✅ All classes available during training (from other events)
  ✅ Realistic deployment scenario

What This Evaluates:
  "Can the model predict faults in a completely unseen fault episode?"

Usage:
    python main_lofeo.py --models tcn --window 64 --horizon 10 --epochs 50
"""

import argparse
import os
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from sklearn.utils.class_weight import compute_class_weight

from utils.data_loader import load_data_for_lofeo
from utils.evaluator import PredictionEvaluator
from utils.visualizer import PredictionVisualizer
from models.tcn_model import TCNModel
from models.lstm_model import LSTMModel
from models.gru_model import GRUModel
from models.cnn_gru_model import CNNGRUModel


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='LOFEO Cross-Validation for Future Fault Prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data parameters
    parser.add_argument('--data', type=str,
                       default='../3_phase_different_faults_simulation.csv',
                       help='Path to CSV data file')
    parser.add_argument('--window', '--window_length', type=int, default=64,
                       help='Window length (W): past samples to use')
    parser.add_argument('--horizon', '--prediction_horizon', type=int, default=10,
                       help='Prediction horizon (Δ): steps ahead')
    parser.add_argument('--stride', type=int, default=1,
                       help='Stride between windows')
    parser.add_argument('--min_event_length', type=int, default=10,
                       help='Minimum samples for valid fault event')
    parser.add_argument('--n_folds', type=int, default=None,
                       help='Number of folds (None = all events)')
    
    # Model parameters
    parser.add_argument('--models', nargs='+', default=['tcn'],
                       choices=['tcn', 'lstm', 'gru', 'cnn-gru', 'all'],
                       help='Models to train')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                       help='Training epochs per fold')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--early_stopping', type=int, default=10,
                       help='Early stopping patience')
    parser.add_argument('--reduce_lr_patience', type=int, default=5,
                       help='Reduce LR patience')
    parser.add_argument('--verbose', type=int, default=1, choices=[0, 1, 2],
                       help='Training verbosity')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='results_lofeo',
                       help='Output directory')
    parser.add_argument('--save_models', action='store_true',
                       help='Save trained models')
    
    return parser.parse_args()


def get_model_instances(args, input_shape, n_classes):
    """Create model instances based on arguments."""
    models = {}
    
    model_map = {
        'tcn': TCNModel,
        'lstm': LSTMModel,
        'gru': GRUModel,
        'cnn-gru': CNNGRUModel
    }
    
    model_names = ['tcn', 'lstm', 'gru', 'cnn-gru'] if 'all' in args.models else args.models
    
    for name in model_names:
        if name in model_map:
            models[name.upper()] = model_map[name](input_shape, n_classes)
    
    return models


def main():
    args = parse_arguments()
    
    print("#" * 80)
    print("# LOFEO CROSS-VALIDATION - TRUE DEPLOYMENT EVALUATION")
    print("#" * 80)
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput directory: {output_dir}\n")
    
    # Load data with LOFEO
    print("="*80)
    print("STEP 1: DATA LOADING WITH EVENT-BASED SPLITTING")
    print("="*80)
    
    folds, loader, event_stats = load_data_for_lofeo(
        args.data,
        window_length=args.window,
        prediction_horizon=args.horizon,
        stride=args.stride,
        min_event_length=args.min_event_length,
        n_folds=args.n_folds
    )
    
    n_folds = len(folds)
    n_classes = folds[0]['n_classes']
    class_names = folds[0]['class_names']
    input_shape = folds[0]['input_shape']
    
    # Save event statistics
    event_stats.to_csv(os.path.join(output_dir, 'event_statistics.csv'), index=False)
    
    # Create models
    print(f"\n{'='*80}")
    print("STEP 2: MODEL CREATION")
    print(f"{'='*80}\n")
    
    model_configs = get_model_instances(args, input_shape, n_classes)
    model_names = list(model_configs.keys())
    print(f"Models to train: {model_names}\n")
    
    # Initialize results storage
    all_fold_results = {model_name: [] for model_name in model_names}
    
    # Cross-validation loop
    print(f"\n{'='*80}")
    print(f"STEP 3: LOFEO CROSS-VALIDATION ({n_folds} FOLDS)")
    print(f"{'='*80}\n")
    
    for fold_idx, fold in enumerate(folds):
        fold_id = fold['fold_id']
        test_event_id = fold['test_event_id']
        test_fault = fold['test_fault_type']
        
        print(f"\n{'='*80}")
        print(f"FOLD {fold_idx + 1}/{n_folds} - Test Event: #{test_event_id} ({test_fault})")
        print(f"{'='*80}")
        
        X_train = fold['X_train']
        y_train = fold['y_train']
        X_test = fold['X_test']
        y_test = fold['y_test']
        
        print(f"Train samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        # Compute class weights for this fold
        unique_classes = np.unique(y_train)
        class_weights_array = compute_class_weight(
            class_weight='balanced',
            classes=unique_classes,
            y=y_train
        )
        
        class_weight_dict = {}
        for i in range(n_classes):
            if i in unique_classes:
                idx = np.where(unique_classes == i)[0][0]
                class_weight_dict[i] = class_weights_array[idx]
            else:
                class_weight_dict[i] = np.mean(class_weights_array)
        
        print(f"\nClass weights for this fold:")
        for cls_idx, weight in class_weight_dict.items():
            count = np.sum(y_train == cls_idx)
            print(f"  Class {cls_idx} ({class_names[cls_idx]:25s}): weight={weight:7.3f}  (n={count:5d})")
        
        # Train each model on this fold
        evaluator = PredictionEvaluator(class_names)
        
        for model_name in model_names:
            print(f"\n{'='*80}")
            print(f"Training {model_name} on Fold {fold_idx + 1}")
            print(f"{'='*80}")
            
            # Create fresh model instance
            model = model_configs[model_name]
            
            # Train (using 20% of train as validation)
            n_val = int(0.2 * len(X_train))
            X_train_fold = X_train[:-n_val]
            y_train_fold = y_train[:-n_val]
            X_val_fold = X_train[-n_val:]
            y_val_fold = y_train[-n_val:]
            
            model.train(
                X_train_fold, y_train_fold,
                X_val_fold, y_val_fold,
                epochs=args.epochs,
                batch_size=args.batch_size,
                verbose=args.verbose,
                early_stopping_patience=args.early_stopping,
                reduce_lr_patience=args.reduce_lr_patience,
                class_weight=class_weight_dict
            )
            
            # Evaluate on test set (held-out event)
            print(f"\nEvaluating {model_name} on held-out event...")
            y_test_pred_proba = model.predict(X_test)
            y_test_pred = np.argmax(y_test_pred_proba, axis=1)
            
            test_results = evaluator.evaluate(y_test, y_test_pred, set_name='Test')
            
            # Store results
            fold_result = {
                'fold_id': fold_id,
                'test_event_id': test_event_id,
                'test_fault_type': test_fault,
                'n_test': len(X_test),
                **test_results
            }
            
            all_fold_results[model_name].append(fold_result)
            
            # Save model if requested
            if args.save_models:
                model_dir = os.path.join(output_dir, f'fold_{fold_id}')
                os.makedirs(model_dir, exist_ok=True)
                model_file = os.path.join(model_dir, f'{model_name.lower()}.keras')
                model.save(model_file)
    
    # Aggregate results across folds
    print(f"\n{'='*80}")
    print("STEP 4: AGGREGATING RESULTS ACROSS FOLDS")
    print(f"{'='*80}\n")
    
    summary_results = []
    
    for model_name in model_names:
        fold_results = all_fold_results[model_name]
        
        # Calculate mean and std across folds
        accuracies = [r['accuracy'] for r in fold_results]
        f1_macros = [r['f1_macro'] for r in fold_results]
        f1_weighteds = [r['f1_weighted'] for r in fold_results]
        
        summary = {
            'model': model_name,
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'mean_f1_macro': np.mean(f1_macros),
            'std_f1_macro': np.std(f1_macros),
            'mean_f1_weighted': np.mean(f1_weighteds),
            'std_f1_weighted': np.std(f1_weighteds),
            'n_folds': n_folds
        }
        
        summary_results.append(summary)
        
        print(f"{model_name}:")
        print(f"  Accuracy:     {summary['mean_accuracy']:.4f} ± {summary['std_accuracy']:.4f}")
        print(f"  F1-Macro:     {summary['mean_f1_macro']:.4f} ± {summary['std_f1_macro']:.4f}")
        print(f"  F1-Weighted:  {summary['mean_f1_weighted']:.4f} ± {summary['std_f1_weighted']:.4f}")
        print()
    
    # Save results
    summary_df = pd.DataFrame(summary_results)
    summary_df.to_csv(os.path.join(output_dir, 'lofeo_summary.csv'), index=False)
    
    # Save detailed fold results
    for model_name in model_names:
        fold_df = pd.DataFrame(all_fold_results[model_name])
        fold_df.to_csv(os.path.join(output_dir, f'fold_results_{model_name.lower()}.csv'), index=False)
    
    print(f"\n{'='*80}")
    print("[OK] LOFEO CROSS-VALIDATION COMPLETE")
    print(f"{'='*80}")
    print(f"\nResults saved to: {output_dir}")
    print(f"\nWhat this evaluated:")
    print(f"  → Can models predict faults in COMPLETELY UNSEEN fault episodes?")
    print(f"  → {n_folds} folds, each holding out one complete fault event")
    print(f"  → No temporal leakage - true deployment scenario")
    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    main()
