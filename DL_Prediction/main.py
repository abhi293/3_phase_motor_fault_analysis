"""
Main Script for Future Fault Class Prediction

This script orchestrates the entire pipeline:
  1. Load data with sliding windows and time-shifted labels
  2. Train temporal DL models (TCN, LSTM, GRU, CNN-GRU)
  3. Evaluate prediction performance
  4. Generate comprehensive visualizations
  5. Optionally: analyze performance vs prediction horizon

Usage:
    python main.py --data ../3_phase_different_faults_simulation.csv --models tcn lstm --window 64 --horizon 10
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

from utils.data_loader import load_data
from utils.evaluator import PredictionEvaluator
from utils.visualizer import PredictionVisualizer
from models.tcn_model import TCNModel
from models.lstm_model import LSTMModel
from models.gru_model import GRUModel
from models.cnn_gru_model import CNNGRUModel


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Future Fault Class Prediction using Deep Learning',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data parameters
    parser.add_argument('--data', type=str, 
                       default='../3_phase_different_faults_simulation.csv',
                       help='Path to CSV data file')
    parser.add_argument('--window', '--window_length', type=int, default=64,
                       help='Window length (W): past samples to use (32, 64, or 128)')
    parser.add_argument('--horizon', '--prediction_horizon', type=int, default=10,
                       help='Prediction horizon (Δ): steps ahead to predict (5, 10, or 20)')
    parser.add_argument('--stride', type=int, default=1,
                       help='Stride for sliding window')
    parser.add_argument('--test_size', type=float, default=0.15,
                       help='Test set fraction (last X%% by time)')
    parser.add_argument('--val_size', type=float, default=0.15,
                       help='Validation set fraction')
    parser.add_argument('--reset_at_fault', action='store_true', default=True,
                       help='Reset windowing at fault transitions')
    
    # Model selection
    parser.add_argument('--models', nargs='+', 
                       choices=['tcn', 'lstm', 'gru', 'cnn_gru', 'all'],
                       default=['tcn'],
                       help='Models to train (space-separated)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                       help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--early_stopping', type=int, default=10,
                       help='Early stopping patience (epochs)')
    parser.add_argument('--reduce_lr_patience', type=int, default=5,
                       help='Learning rate reduction patience')
    
    # TCN parameters
    parser.add_argument('--tcn_blocks', type=int, default=4,
                       help='Number of TCN blocks')
    parser.add_argument('--tcn_filters', type=int, default=64,
                       help='Number of filters per TCN block')
    parser.add_argument('--tcn_kernel', type=int, default=3,
                       help='Kernel size for TCN convolutions')
    
    # LSTM/GRU parameters
    parser.add_argument('--lstm_units', type=int, nargs='+', default=[128, 64],
                       help='LSTM layer sizes (space-separated)')
    parser.add_argument('--gru_units', type=int, nargs='+', default=[128, 64],
                       help='GRU layer sizes (space-separated)')
    parser.add_argument('--recurrent_dropout', type=float, default=0.2,
                       help='Recurrent dropout rate')
    
    # CNN-GRU parameters
    parser.add_argument('--conv_filters', type=int, nargs='+', default=[64, 128],
                       help='CNN filter counts (space-separated)')
    parser.add_argument('--conv_kernel', type=int, default=3,
                       help='CNN kernel size')
    parser.add_argument('--pool_size', type=int, default=2,
                       help='Pooling size for CNN')
    
    # General model parameters
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate')
    parser.add_argument('--dense_units', type=int, default=64,
                       help='Dense layer units before output')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--save_models', action='store_true', default=True,
                       help='Save trained models')
    parser.add_argument('--verbose', type=int, default=1,
                       help='Training verbosity (0, 1, or 2)')
    
    # Horizon analysis
    parser.add_argument('--horizon_analysis', action='store_true',
                       help='Run prediction horizon analysis (Δ=5,10,20)')
    parser.add_argument('--horizon_model', type=str, default='tcn',
                       choices=['tcn', 'lstm', 'gru', 'cnn_gru'],
                       help='Model for horizon analysis')
    
    return parser.parse_args()


def get_model_instances(args, input_shape, n_classes):
    """
    Create model instances based on command-line arguments.
    
    Args:
        args: parsed command-line arguments
        input_shape: (window_length, n_features)
        n_classes: number of fault classes
        
    Returns:
        Dictionary mapping model_name to model instance
    """
    models = {}
    
    model_list = args.models
    if 'all' in model_list:
        model_list = ['tcn', 'lstm', 'gru', 'cnn_gru']
    
    for model_name in model_list:
        if model_name == 'tcn':
            models['TCN'] = TCNModel(
                input_shape=input_shape,
                n_classes=n_classes,
                num_blocks=args.tcn_blocks,
                filters=args.tcn_filters,
                kernel_size=args.tcn_kernel,
                dropout_rate=args.dropout,
                dense_units=args.dense_units,
                learning_rate=args.learning_rate
            )
        
        elif model_name == 'lstm':
            models['LSTM'] = LSTMModel(
                input_shape=input_shape,
                n_classes=n_classes,
                lstm_units=args.lstm_units,
                dropout_rate=args.dropout,
                recurrent_dropout=args.recurrent_dropout,
                dense_units=args.dense_units,
                learning_rate=args.learning_rate
            )
        
        elif model_name == 'gru':
            models['GRU'] = GRUModel(
                input_shape=input_shape,
                n_classes=n_classes,
                gru_units=args.gru_units,
                dropout_rate=args.dropout,
                recurrent_dropout=args.recurrent_dropout,
                dense_units=args.dense_units,
                learning_rate=args.learning_rate
            )
        
        elif model_name == 'cnn_gru':
            models['CNN-GRU'] = CNNGRUModel(
                input_shape=input_shape,
                n_classes=n_classes,
                conv_filters=args.conv_filters,
                conv_kernel_size=args.conv_kernel,
                pool_size=args.pool_size,
                gru_units=args.gru_units,
                dropout_rate=args.dropout,
                recurrent_dropout=args.recurrent_dropout,
                dense_units=args.dense_units,
                learning_rate=args.learning_rate
            )
    
    return models


def main():
    """Main execution function."""
    # Parse arguments
    args = parse_arguments()
    
    print(f"\n{'#'*80}")
    print("# FUTURE FAULT CLASS PREDICTION - DEEP LEARNING PIPELINE")
    print(f"{'#'*80}\n")
    
    # Create timestamped output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(args.output_dir, f'run_{timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    print(f"Output directory: {run_dir}\n")
    
    # Save configuration
    config_file = os.path.join(run_dir, 'config.txt')
    with open(config_file, 'w') as f:
        f.write("Configuration:\n")
        f.write("="*80 + "\n")
        for arg, value in sorted(vars(args).items()):
            f.write(f"{arg}: {value}\n")
    print(f"[OK] Saved configuration to {config_file}\n")
    
    # Load and prepare data
    print(f"{'='*80}")
    print("STEP 1: DATA LOADING AND PREPARATION")
    print(f"{'='*80}")
    
    data_dict, loader = load_data(
        filepath=args.data,
        window_length=args.window,
        prediction_horizon=args.horizon,
        stride=args.stride,
        test_size=args.test_size,
        val_size=args.val_size,
        reset_at_fault_transition=args.reset_at_fault
    )
    
    # Extract data
    X_train, X_val, X_test = data_dict['X_train'], data_dict['X_val'], data_dict['X_test']
    y_train, y_val, y_test = data_dict['y_train'], data_dict['y_val'], data_dict['y_test']
    input_shape = data_dict['input_shape']
    n_classes = data_dict['n_classes']
    class_names = data_dict['class_names']
    
    # Compute class weights to handle imbalance
    print(f"\n{'='*80}")
    print("COMPUTING CLASS WEIGHTS FOR IMBALANCED DATA")
    print(f"{'='*80}")
    
    # Get classes present in training data
    unique_classes = np.unique(y_train)
    
    # Compute balanced class weights
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=y_train
    )
    
    # Create full class weight dictionary for all classes (0 to n_classes-1)
    class_weight_dict = {}
    for i in range(n_classes):
        if i in unique_classes:
            idx = np.where(unique_classes == i)[0][0]
            class_weight_dict[i] = class_weights_array[idx]
        else:
            # For missing classes, assign average weight
            class_weight_dict[i] = np.mean(class_weights_array)
    
    print(f"Class weights computed:")
    for cls_idx, weight in class_weight_dict.items():
        count = np.sum(y_train == cls_idx)
        print(f"  Class {cls_idx} ({class_names[cls_idx]:25s}): weight={weight:7.3f}  (n={count:5d})")
    print(f"{'='*80}\n")
    
    # Create models
    print(f"\n{'='*80}")
    print("STEP 2: MODEL CREATION")
    print(f"{'='*80}\n")
    
    models = get_model_instances(args, input_shape, n_classes)
    print(f"Models to train: {list(models.keys())}\n")
    
    # Training and evaluation storage
    all_results = {
        'train': {},
        'val': {},
        'test': {},
        'predictions': {},
        'y_true_test': y_test
    }
    
    # Train each model
    print(f"\n{'='*80}")
    print("STEP 3: MODEL TRAINING")
    print(f"{'='*80}")
    
    evaluator = PredictionEvaluator(class_names)
    
    for model_name, model in models.items():
        print(f"\n{'='*80}")
        print(f"Training {model_name}")
        print(f"{'='*80}")
        
        # Train with class weights
        model.train(
            X_train, y_train,
            X_val, y_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            verbose=args.verbose,
            early_stopping_patience=args.early_stopping,
            reduce_lr_patience=args.reduce_lr_patience,
            class_weight=class_weight_dict
        )
        
        # Evaluate on all sets
        print(f"\nEvaluating {model_name}...")
        
        # Train set
        y_train_pred_proba = model.predict(X_train)
        y_train_pred = np.argmax(y_train_pred_proba, axis=1)
        train_results = evaluator.evaluate(y_train, y_train_pred, set_name='Train')
        all_results['train'][model_name] = train_results
        
        # Validation set
        y_val_pred_proba = model.predict(X_val)
        y_val_pred = np.argmax(y_val_pred_proba, axis=1)
        val_results = evaluator.evaluate(y_val, y_val_pred, set_name='Validation')
        all_results['val'][model_name] = val_results
        
        # Test set
        y_test_pred_proba = model.predict(X_test)
        y_test_pred = np.argmax(y_test_pred_proba, axis=1)
        test_results = evaluator.evaluate(y_test, y_test_pred, set_name='Test')
        all_results['test'][model_name] = test_results
        all_results['predictions'][model_name] = y_test_pred
        
        # Save model
        if args.save_models:
            model_path = os.path.join(run_dir, f'{model_name.lower().replace(" ", "_")}')
            model.save(model_path)
    
    # Generate visualizations
    print(f"\n{'='*80}")
    print("STEP 4: GENERATING VISUALIZATIONS")
    print(f"{'='*80}\n")
    
    visualizer = PredictionVisualizer(output_dir=run_dir, bold_fonts=True, dpi=300)
    
    # Generate full report
    data_info = {
        'class_names': class_names,
        'n_classes': n_classes,
        'window_length': args.window,
        'prediction_horizon': args.horizon
    }
    
    outputs = visualizer.generate_full_report(all_results, data_info)
    
    # Generate training history plots
    print(f"\n[Training History] Creating training curves...")
    for model_name, model in models.items():
        if model.history is not None:
            visualizer.plot_training_history(model.history, model_name)
    
    # Horizon analysis (optional)
    if args.horizon_analysis:
        print(f"\n{'='*80}")
        print("STEP 5: PREDICTION HORIZON ANALYSIS")
        print(f"{'='*80}\n")
        
        print(f"Analyzing how prediction accuracy varies with horizon (Δ)...")
        print(f"Selected model: {args.horizon_model.upper()}\n")
        
        horizon_results = []
        horizons = [5, 10, 20]
        
        for horizon in horizons:
            print(f"\nTraining with Δ={horizon}...")
            
            # Reload data with new horizon
            data_h, loader_h = load_data(
                filepath=args.data,
                window_length=args.window,
                prediction_horizon=horizon,
                stride=args.stride,
                test_size=args.test_size,
                val_size=args.val_size,
                reset_at_fault_transition=args.reset_at_fault
            )
            
            # Create and train model
            if args.horizon_model == 'tcn':
                model_h = TCNModel(
                    input_shape=input_shape,
                    n_classes=n_classes,
                    num_blocks=args.tcn_blocks,
                    filters=args.tcn_filters,
                    kernel_size=args.tcn_kernel,
                    dropout_rate=args.dropout,
                    dense_units=args.dense_units,
                    learning_rate=args.learning_rate
                )
            elif args.horizon_model == 'lstm':
                model_h = LSTMModel(input_shape, n_classes, lstm_units=args.lstm_units)
            elif args.horizon_model == 'gru':
                model_h = GRUModel(input_shape, n_classes, gru_units=args.gru_units)
            else:
                model_h = CNNGRUModel(input_shape, n_classes)
            
            model_h.train(
                data_h['X_train'], data_h['y_train'],
                data_h['X_val'], data_h['y_val'],
                epochs=args.epochs,
                batch_size=args.batch_size,
                verbose=0  # Suppress output for cleaner display
            )
            
            # Evaluate
            y_pred_h = np.argmax(model_h.predict(data_h['X_test']), axis=1)
            results_h = evaluator.evaluate(data_h['y_test'], y_pred_h, set_name=f'Test (Δ={horizon})')
            
            horizon_results.append({
                'horizon': horizon,
                'accuracy': results_h['accuracy'],
                'f1_macro': results_h['f1_macro'],
                'f1_weighted': results_h['f1_weighted']
            })
        
        # Plot horizon analysis
        visualizer.plot_horizon_analysis(horizon_results, args.horizon_model.upper())
        
        # Print comparison
        evaluator.compare_horizons({h: r for h, r in zip(horizons, 
                                    [evaluator.evaluate(data_h['y_test'], 
                                     np.argmax(model_h.predict(data_h['X_test']), axis=1), 
                                     set_name=f'Δ={h}') for h in horizons])})
    
    # Final summary
    print(f"\n{'='*80}")
    print("[OK] PIPELINE COMPLETE")
    print(f"{'='*80}")
    print(f"\nResults saved to: {run_dir}")
    print(f"\nTest Set Performance Summary:")
    print(f"{'Model':<20} {'Accuracy':>12} {'F1-Macro':>12} {'F1-Weighted':>12}")
    print(f"{'-'*60}")
    for model_name in sorted(all_results['test'].keys(), 
                            key=lambda x: all_results['test'][x]['f1_macro'], 
                            reverse=True):
        results = all_results['test'][model_name]
        print(f"{model_name:<20} "
              f"{results['accuracy']*100:11.2f}% "
              f"{results['f1_macro']*100:11.2f}% "
              f"{results['f1_weighted']*100:11.2f}%")
    
    print(f"\n{'='*80}")
    print(f"Prediction horizon: Δ={args.horizon} steps ahead")
    print(f"Window length: W={args.window} samples")
    print(f"Total files generated: {sum(len(v) for v in outputs.values())}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
