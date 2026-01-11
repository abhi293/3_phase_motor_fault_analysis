"""
Quick start example script for ML benchmarking.
This demonstrates how to run different configurations.
"""

# Example 1: Run with default 5 models
# python main.py

# Example 2: Run specific models
# python main.py --models knn svm random_forest

# Example 3: Run all available models
# python main.py --models all

# Example 4: Custom hyperparameters for Random Forest
# python main.py --models random_forest --rf_n_estimators 200 --rf_max_depth 20

# Example 5: Custom MLP configuration with training history
# python main.py --models mlp --mlp_hidden_layers 128 64 32 --mlp_epochs 300 --mlp_learning_rate 0.001 --mlp_activation relu

# Example 6: Multiple models with custom settings
# python main.py --models knn naive_bayes random_forest svm gradient_boosting mlp --knn_neighbors 7 --rf_n_estimators 150 --svm_kernel linear --mlp_epochs 250

# Example 7: Save trained models
# python main.py --save_models

# Example 8: Custom data split
# python main.py --test_size 0.25 --val_size 0.15

# Example 9: Full configuration for benchmarking
# python main.py --models all --rf_n_estimators 200 --svm_kernel rbf --mlp_hidden_layers 100 50 25 --mlp_epochs 300 --gb_n_estimators 150 --save_models --verbose 1

print("Available commands:")
print("\n1. Default run (5 models):")
print("   python main.py")
print("\n2. All models:")
print("   python main.py --models all")
print("\n3. Specific models:")
print("   python main.py --models knn svm random_forest")
print("\n4. With custom hyperparameters:")
print("   python main.py --models random_forest mlp --rf_n_estimators 200 --mlp_epochs 300")
print("\n5. Save trained models:")
print("   python main.py --save_models")
print("\nFor more options, run: python main.py --help")
