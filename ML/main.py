"""
Main script for benchmarking ML models on induction motor fault detection.
Run from terminal with various arguments for customization.
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Import models
from models.knn_model import KNNModel
from models.naive_bayes_model import NaiveBayesModel
from models.decision_tree_model import DecisionTreeModel
from models.random_forest_model import RandomForestModel
from models.logistic_regression_model import LogisticRegressionModel
from models.svm_model import SVMModel
from models.gradient_boosting_model import GradientBoostingModel
from models.mlp_model import MLPModel
from models.aquila_svm_model import AquilaSVMModel
from models.aquila_xgboost_model import AquilaXGBoostModel

# Import utilities
from utils.data_loader import load_and_preprocess_data
from utils.visualizer import Visualizer
from utils.evaluator import Evaluator


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='ML Benchmarking for Fault Detection')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, 
                        default='3_phase_different_faults_simulation.csv',
                        help='Path to dataset CSV file')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Test set size ratio (default: 0.2)')
    parser.add_argument('--val_size', type=float, default=0.1,
                        help='Validation set size ratio (default: 0.1)')
    parser.add_argument('--random_state', type=int, default=42,
                        help='Random state for reproducibility (default: 42)')
    
    # Model selection
    parser.add_argument('--models', nargs='+', 
                        default=['knn', 'naive_bayes', 'random_forest', 'logistic_regression', 'svm'],
                        choices=['knn', 'naive_bayes', 'decision_tree', 'random_forest', 
                                'logistic_regression', 'svm', 'gradient_boosting', 'mlp', 
                                'aquila_svm', 'aquila_xgboost', 'all'],
                        help='Models to train (default: knn, naive_bayes, random_forest, logistic_regression, svm)')
    
    # Model hyperparameters - KNN
    parser.add_argument('--knn_neighbors', type=int, default=5,
                        help='Number of neighbors for KNN (default: 5)')
    parser.add_argument('--knn_weights', type=str, default='uniform',
                        choices=['uniform', 'distance'],
                        help='Weight function for KNN (default: uniform)')
    
    # Model hyperparameters - Random Forest
    parser.add_argument('--rf_n_estimators', type=int, default=100,
                        help='Number of trees in Random Forest (default: 100)')
    parser.add_argument('--rf_max_depth', type=int, default=None,
                        help='Max depth of Random Forest trees (default: None)')
    
    # Model hyperparameters - Decision Tree
    parser.add_argument('--dt_max_depth', type=int, default=None,
                        help='Max depth of Decision Tree (default: None)')
    parser.add_argument('--dt_criterion', type=str, default='gini',
                        choices=['gini', 'entropy'],
                        help='Split criterion for Decision Tree (default: gini)')
    
    # Model hyperparameters - SVM
    parser.add_argument('--svm_kernel', type=str, default='rbf',
                        choices=['linear', 'poly', 'rbf', 'sigmoid'],
                        help='Kernel for SVM (default: rbf)')
    parser.add_argument('--svm_c', type=float, default=1.0,
                        help='Regularization parameter for SVM (default: 1.0)')
    
    # Model hyperparameters - Logistic Regression
    parser.add_argument('--lr_c', type=float, default=1.0,
                        help='Inverse regularization strength for LR (default: 1.0)')
    parser.add_argument('--lr_max_iter', type=int, default=1000,
                        help='Max iterations for LR (default: 1000)')
    parser.add_argument('--lr_solver', type=str, default='lbfgs',
                        choices=['newton-cg', 'lbfgs', 'liblinear', 'sag', 'saga'],
                        help='Solver for LR (default: lbfgs)')
    
    # Model hyperparameters - Gradient Boosting
    parser.add_argument('--gb_n_estimators', type=int, default=100,
                        help='Number of boosting stages for GB (default: 100)')
    parser.add_argument('--gb_learning_rate', type=float, default=0.1,
                        help='Learning rate for GB (default: 0.1)')
    
    # Model hyperparameters - MLP (Neural Network)
    parser.add_argument('--mlp_hidden_layers', nargs='+', type=int, 
                        default=[100, 50],
                        help='Hidden layer sizes for MLP (default: 100 50)')
    parser.add_argument('--mlp_activation', type=str, default='relu',
                        choices=['relu', 'tanh', 'logistic'],
                        help='Activation function for MLP (default: relu)')
    parser.add_argument('--mlp_optimizer', type=str, default='adam',
                        choices=['adam', 'sgd', 'lbfgs'],
                        help='Optimizer for MLP (default: adam)')
    parser.add_argument('--mlp_learning_rate', type=float, default=0.001,
                        help='Learning rate for MLP (default: 0.001)')
    parser.add_argument('--mlp_epochs', type=int, default=200,
                        help='Max iterations/epochs for MLP (default: 200)')
    parser.add_argument('--mlp_batch_size', type=int, default=32,
                        help='Batch size for MLP (default: 32)')
    
    # Model hyperparameters - Aquila Optimization
    parser.add_argument('--aquila_iterations', type=int, default=30,
                        help='Number of Aquila optimization iterations (default: 30)')
    parser.add_argument('--aquila_agents', type=int, default=20,
                        help='Number of Aquila search agents (default: 20)')
    parser.add_argument('--aquila_svm_kernel', type=str, default='rbf',
                        choices=['linear', 'rbf', 'poly', 'sigmoid'],
                        help='Kernel for Aquila+SVM (default: rbf)')
    
    # Output parameters
    parser.add_argument('--results_dir', type=str, default='results',
                        help='Directory to save results (default: results)')
    parser.add_argument('--save_models', action='store_true',
                        help='Save trained models')
    parser.add_argument('--verbose', type=int, default=1,
                        help='Verbosity level (0, 1, 2) (default: 1)')
    
    return parser.parse_args()


def get_model_instances(args):
    """Initialize model instances based on arguments."""
    models_dict = {
        'knn': KNNModel(
            n_neighbors=args.knn_neighbors,
            weights=args.knn_weights
        ),
        'naive_bayes': NaiveBayesModel(),
        'decision_tree': DecisionTreeModel(
            max_depth=args.dt_max_depth,
            criterion=args.dt_criterion,
            random_state=args.random_state
        ),
        'random_forest': RandomForestModel(
            n_estimators=args.rf_n_estimators,
            max_depth=args.rf_max_depth,
            random_state=args.random_state
        ),
        'logistic_regression': LogisticRegressionModel(
            C=args.lr_c,
            max_iter=args.lr_max_iter,
            solver=args.lr_solver,
            random_state=args.random_state
        ),
        'svm': SVMModel(
            kernel=args.svm_kernel,
            C=args.svm_c,
            random_state=args.random_state
        ),
        'gradient_boosting': GradientBoostingModel(
            n_estimators=args.gb_n_estimators,
            learning_rate=args.gb_learning_rate,
            random_state=args.random_state
        ),
        'mlp': MLPModel(
            hidden_layer_sizes=tuple(args.mlp_hidden_layers),
            activation=args.mlp_activation,
            solver=args.mlp_optimizer,
            learning_rate_init=args.mlp_learning_rate,
            max_iter=args.mlp_epochs,
            batch_size=args.mlp_batch_size,
            random_state=args.random_state,
            verbose=args.verbose > 1
        ),
        'aquila_svm': AquilaSVMModel(
            n_iterations=args.aquila_iterations,
            n_agents=args.aquila_agents,
            kernel=args.aquila_svm_kernel,
            random_state=args.random_state
        ),
        'aquila_xgboost': AquilaXGBoostModel(
            n_iterations=args.aquila_iterations,
            n_agents=args.aquila_agents,
            random_state=args.random_state
        )
    }
    
    # Select models
    if 'all' in args.models:
        selected_models = models_dict
    else:
        selected_models = {name: models_dict[name] for name in args.models if name in models_dict}
    
    return selected_models


def main():
    """Main execution function."""
    # Parse arguments
    args = parse_arguments()
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(args.results_dir, f'run_{timestamp}')
    os.makedirs(results_path, exist_ok=True)
    
    # Save configuration
    config_df = pd.DataFrame([vars(args)])
    config_df.to_csv(os.path.join(results_path, 'config.csv'), index=False)
    
    if args.verbose:
        print("=" * 80)
        print("ML BENCHMARKING FOR FAULT DETECTION")
        print("=" * 80)
        print(f"\nResults will be saved to: {results_path}\n")
    
    # Load and preprocess data
    if args.verbose:
        print("Loading and preprocessing data...")
    
    X_train, X_val, X_test, y_train, y_val, y_test, label_encoder = load_and_preprocess_data(
        data_path=args.data_path,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        verbose=args.verbose
    )
    
    if args.verbose:
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Validation samples: {X_val.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")
        print(f"Features: {X_train.shape[1]}")
        print(f"Classes: {len(label_encoder.classes_)}")
        print(f"Class names: {label_encoder.classes_}")
        print()
    
    # Initialize models
    models = get_model_instances(args)
    
    if args.verbose:
        print(f"Models to train: {list(models.keys())}\n")
        print("=" * 80)
    
    # Train and evaluate models
    results = {}
    evaluator = Evaluator(label_encoder.classes_)
    
    for model_name, model in models.items():
        if args.verbose:
            print(f"\n{'=' * 80}")
            print(f"Training {model_name.upper().replace('_', ' ')}")
            print(f"{'=' * 80}\n")
        
        try:
            # Train model
            history = model.train(X_train, y_train, X_val, y_val, verbose=args.verbose)
            
            # Make predictions
            y_train_pred = model.predict(X_train)
            y_val_pred = model.predict(X_val)
            y_test_pred = model.predict(X_test)
            
            # Evaluate
            metrics = evaluator.evaluate(
                y_train, y_train_pred,
                y_val, y_val_pred,
                y_test, y_test_pred,
                model_name=model_name
            )
            
            # Store results
            results[model_name] = {
                'model': model,
                'history': history,
                'metrics': metrics,
                'predictions': {
                    'train': y_train_pred,
                    'val': y_val_pred,
                    'test': y_test_pred
                }
            }
            
            if args.verbose:
                print(f"\n{model_name} Test Accuracy: {metrics['test_accuracy']:.4f}")
                print(f"{model_name} Test F1-Score: {metrics['test_f1']:.4f}")
            
            # Save model if requested
            if args.save_models:
                model.save(os.path.join(results_path, f'{model_name}_model.pkl'))
                
        except Exception as e:
            print(f"Error training {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    if args.verbose:
        print(f"\n{'=' * 80}")
        print("TRAINING COMPLETED")
        print(f"{'=' * 80}\n")
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        name: res['metrics'] for name, res in results.items()
    }).T
    metrics_df.to_csv(os.path.join(results_path, 'metrics_summary.csv'))
    
    if args.verbose:
        print("\nMetrics Summary:")
        print(metrics_df.to_string())
        print()
    
    # Generate visualizations
    if args.verbose:
        print(f"\n{'=' * 80}")
        print("GENERATING VISUALIZATIONS")
        print(f"{'=' * 80}\n")
    
    visualizer = Visualizer(results_path)
    
    # 1. Model comparison - individual bar charts for each metric
    visualizer.plot_model_comparison(results)
    
    # 2. Training history plots (for models that support it)
    visualizer.plot_training_history(results, save_name='training_history.png')
    
    # 3. Individual confusion matrices for each model
    visualizer.plot_confusion_matrices(
        results, y_test, label_encoder.classes_
    )
    
    # 4. Individual classification reports for each model
    visualizer.plot_classification_reports(
        results, y_test, label_encoder.classes_
    )
    
    # 5. ROC curves (for binary/multi-class)
    visualizer.plot_roc_curves(
        results, y_test, X_test, len(label_encoder.classes_),
        save_name='roc_curves.png'
    )
    
    # 6. Precision-Recall curves
    visualizer.plot_precision_recall_curves(
        results, y_test, X_test, len(label_encoder.classes_),
        save_name='precision_recall_curves.png'
    )
    
    if args.verbose:
        print(f"\n{'=' * 80}")
        print("BENCHMARKING COMPLETE")
        print(f"{'=' * 80}")
        print(f"\nAll results saved to: {results_path}")
        print("\nGenerated files:")
        print(f"  - config.csv")
        print(f"  - metrics_summary.csv")
        print(f"  - accuracy_comparison.png")
        print(f"  - precision_comparison.png")
        print(f"  - recall_comparison.png")
        print(f"  - f1_score_comparison.png")
        print(f"  - training_history.png (if applicable)")
        print(f"  - confusion_matrix_[model_name].png (for each model)")
        print(f"  - classification_report_[model_name].png (for each model)")
        print(f"  - roc_curves.png")
        print(f"  - precision_recall_curves.png")
        print(f"  - precision_recall_curves.png")
        if args.save_models:
            print(f"  - [model_name]_model.pkl (saved models)")
        print()


if __name__ == '__main__':
    main()
