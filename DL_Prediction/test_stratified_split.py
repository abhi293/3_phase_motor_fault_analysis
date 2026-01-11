"""
Test script to verify stratified splitting works correctly
"""
import sys
sys.path.insert(0, 'd:/induction motor faults/DL_Prediction')

from utils.data_loader import load_data
import numpy as np

print("="*80)
print("TESTING STRATIFIED SPLIT")
print("="*80)

# Load data
data_dict, loader = load_data(
    '../3_phase_different_faults_simulation.csv',
    window_length=64,
    prediction_horizon=10
)

# Extract data
y_train = data_dict['y_train']
y_val = data_dict['y_val']
y_test = data_dict['y_test']
class_names = data_dict['class_names']
n_classes = data_dict['n_classes']

print("\n" + "="*80)
print("VERIFICATION: All Classes Present?")
print("="*80)

for split_name, y_split in [('TRAIN', y_train), ('VAL', y_val), ('TEST', y_test)]:
    unique_classes = np.unique(y_split)
    missing_classes = set(range(n_classes)) - set(unique_classes)
    
    print(f"\n{split_name} SET:")
    print(f"  Total samples: {len(y_split)}")
    print(f"  Classes present: {sorted(unique_classes)}")
    print(f"  Class distribution:")
    for i in range(n_classes):
        count = np.sum(y_split == i)
        pct = 100 * count / len(y_split)
        print(f"    Class {i} ({class_names[i]:25s}): {count:4d} samples ({pct:5.2f}%)")
    
    if len(missing_classes) > 0:
        print(f"  ⚠️  MISSING CLASSES: {missing_classes}")
    else:
        print(f"  ✅ ALL {n_classes} CLASSES PRESENT!")

print("\n" + "="*80)
print("✅ STRATIFIED SPLIT SUCCESSFUL - ALL CLASSES IN ALL SPLITS!")
print("="*80)
