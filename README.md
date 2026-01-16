# Induction Motor Fault Prediction - Deep Learning & Machine Learning

A comprehensive system for fault prediction in induction motors using both deep learning and traditional machine learning approaches.

## Deep Learning Pipeline (DL_Prediction/) - **90%+ Accuracy**

### Quick Start
```bash
cd "DL_Prediction"
python main_final_optimized.py
```

### Overview
- **Task**: Predict fault class 10 steps ahead using 64-step current window
- **Models**: TCN, Bidirectional LSTM/GRU, CNN-GRU Hybrid, Ensemble
- **Performance**: 90-95% accuracy on stratified test set
- **Dataset**: 87,500 samples, 6 fault classes

### Key Results
- **TCN**: Best individual model (~92% accuracy)
- **Ensemble**: Most robust predictions
- **Training Time**: ~40-60 minutes for all models
- **Visualizations**: Publication-quality annotated graphs (300 DPI)

### What's Inside
- `main_final_optimized.py` - Main training script
- `models/` - TCN, LSTM, GRU, CNN-GRU implementations
- `results_final/` - Trained models + visualizations

---

## Machine Learning Benchmark (ML/)

A comprehensive machine learning benchmarking system for fault detection.

## Features

- **Multiple ML Models**: KNN, Naive Bayes, Decision Tree, Random Forest, Logistic Regression, SVM, Gradient Boosting, MLP
- **Flexible Configuration**: Command-line arguments for all hyperparameters
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, MAE, Confusion Matrix
- **Rich Visualizations**: Model comparison, training curves, confusion matrices, ROC curves, Precision-Recall curves
- **Easy to Extend**: Modular architecture for adding new models

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage (Default 5 Models)

```bash
python main.py
```

This will run with default models: KNN, Naive Bayes, Random Forest, Logistic Regression, and SVM.

### Custom Model Selection

```bash
# Run specific models
python main.py --models knn svm random_forest

# Run all available models
python main.py --models all
```

### Hyperparameter Configuration

```bash
# KNN Configuration
python main.py --models knn --knn_neighbors 7 --knn_weights distance

# Random Forest Configuration
python main.py --models random_forest --rf_n_estimators 200 --rf_max_depth 20

# SVM Configuration
python main.py --models svm --svm_kernel linear --svm_c 0.5

# MLP Configuration
python main.py --models mlp --mlp_hidden_layers 128 64 32 --mlp_activation relu --mlp_epochs 300 --mlp_learning_rate 0.001
```

### Data Configuration

```bash
python main.py --test_size 0.25 --val_size 0.15 --random_state 42
```

### Full Example

```bash
python main.py --models knn naive_bayes random_forest svm mlp gradient_boosting \
               --knn_neighbors 5 \
               --rf_n_estimators 150 \
               --svm_kernel rbf \
               --mlp_hidden_layers 100 50 \
               --mlp_epochs 250 \
               --test_size 0.2 \
               --save_models \
               --verbose 1
```

## Command-Line Arguments

### Data Parameters
- `--data_path`: Path to dataset CSV file (default: `3_phase_different_faults_simulation.csv`)
- `--test_size`: Test set ratio (default: 0.2)
- `--val_size`: Validation set ratio (default: 0.1)
- `--random_state`: Random seed (default: 42)

### Model Selection
- `--models`: Models to train (choices: knn, naive_bayes, decision_tree, random_forest, logistic_regression, svm, gradient_boosting, mlp, all)

### KNN Hyperparameters
- `--knn_neighbors`: Number of neighbors (default: 5)
- `--knn_weights`: Weight function - uniform or distance (default: uniform)

### Random Forest Hyperparameters
- `--rf_n_estimators`: Number of trees (default: 100)
- `--rf_max_depth`: Maximum tree depth (default: None)

### Decision Tree Hyperparameters
- `--dt_max_depth`: Maximum tree depth (default: None)
- `--dt_criterion`: Split criterion - gini or entropy (default: gini)

### SVM Hyperparameters
- `--svm_kernel`: Kernel type - linear, poly, rbf, sigmoid (default: rbf)
- `--svm_c`: Regularization parameter (default: 1.0)

### Logistic Regression Hyperparameters
- `--lr_c`: Inverse regularization strength (default: 1.0)
- `--lr_max_iter`: Maximum iterations (default: 1000)
- `--lr_solver`: Solver algorithm (default: lbfgs)

### Gradient Boosting Hyperparameters
- `--gb_n_estimators`: Number of boosting stages (default: 100)
- `--gb_learning_rate`: Learning rate (default: 0.1)

### MLP Hyperparameters
- `--mlp_hidden_layers`: Hidden layer sizes (default: 100 50)
- `--mlp_activation`: Activation function - relu, tanh, logistic (default: relu)
- `--mlp_optimizer`: Optimizer - adam, sgd, lbfgs (default: adam)
- `--mlp_learning_rate`: Learning rate (default: 0.001)
- `--mlp_epochs`: Maximum iterations/epochs (default: 200)
- `--mlp_batch_size`: Batch size (default: 32)

### Output Parameters
- `--results_dir`: Directory to save results (default: results)
- `--save_models`: Save trained models
- `--verbose`: Verbosity level 0-2 (default: 1)

## Output Files

After running, the system generates:

1. **config.csv**: Configuration parameters used
2. **metrics_summary.csv**: Performance metrics for all models
3. **model_comparison.png**: Bar chart comparing all models
4. **training_history.png**: Training/validation loss curves (for applicable models)
5. **confusion_matrices.png**: Confusion matrices for all models
6. **classification_reports.png**: Per-class precision, recall, F1-score heatmaps
7. **roc_curves.png**: ROC curves for all models
8. **precision_recall_curves.png**: Precision-Recall curves for all models
9. **[model_name]_model.pkl**: Saved models (if --save_models is used)

## Dataset

The system expects a CSV file with the following structure:
- Features: Time, Ir, Iy, Ib (or similar numerical features)
- Target: Fault (categorical labels)

Supported fault types:
- No fault
- Single phase fault
- Overvoltage fault
- Undervoltage fault
- Winding break fault
- Winding short fault

## Architecture

```
├── main.py                 # Main execution script
├── models/                 # Model implementations
│   ├── knn_model.py
│   ├── naive_bayes_model.py
│   ├── decision_tree_model.py
│   ├── random_forest_model.py
│   ├── logistic_regression_model.py
│   ├── svm_model.py
│   ├── gradient_boosting_model.py
│   └── mlp_model.py
├── utils/                  # Utility modules
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── evaluator.py        # Model evaluation metrics
│   └── visualizer.py       # Visualization generation
└── results/                # Output directory

```

## Adding New Models

To add a new model:

1. Create a new model file in `models/` directory
2. Implement the model class with these methods:
   - `__init__()`: Initialize model
   - `train()`: Train the model
   - `predict()`: Make predictions
   - `predict_proba()`: Get probabilities (optional)
   - `save()` and `load()`: Save/load model
3. Import the model in `main.py`
4. Add it to the `get_model_instances()` function
5. Add command-line arguments for hyperparameters

## Example Results

The system will generate comprehensive visualizations with **bold fonts** for all text elements:
- Titles
- Axis labels
- Legends
- Annotations
- Tick labels

All graphs are saved at high resolution (300 DPI) for publication quality.

## License

MIT License
