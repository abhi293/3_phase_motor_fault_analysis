"""
Quick test to verify the evaluation fix works with missing classes.
"""

import numpy as np
import sys
sys.path.insert(0, '.')

from utils.evaluator import PredictionEvaluator

# Simulate the problem: only 4 out of 6 classes present
class_names = ['No fault', 'overvoltage fault', 'single phase fault', 
               'undervoltage fault', 'winding break fault', 'windingshort fault']

# True labels: only classes 0, 2, 4, 5 present (like in training set)
y_true = np.array([0, 0, 0, 0, 2, 2, 4, 4, 5, 5] * 10)
# Predictions: same classes
y_pred = np.array([0, 0, 0, 0, 2, 2, 4, 4, 5, 5] * 10)

print("Testing evaluation with missing classes...")
print(f"Unique classes in data: {np.unique(y_true)}")
print(f"Total expected classes: {len(class_names)}")

evaluator = PredictionEvaluator(class_names)

try:
    results = evaluator.evaluate(y_true, y_pred, set_name='Test')
    print("\n✅ SUCCESS! Evaluation completed without errors.")
    print(f"Accuracy: {results['accuracy']*100:.2f}%")
    print(f"F1-Macro: {results['f1_macro']*100:.2f}%")
    print(f"Confusion Matrix shape: {results['confusion_matrix'].shape}")
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
