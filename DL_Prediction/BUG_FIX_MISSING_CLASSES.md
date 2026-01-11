# Bug Fix: Missing Classes in Evaluation

## Problem

When running the DL prediction pipeline with time-based data splits, not all fault classes were present in each split (train/val/test) due to the temporal nature of the dataset. This caused a `ValueError` in the evaluation:

```
ValueError: Number of classes, 4, does not match size of target_names, 6. 
Try specifying the labels parameter
```

### Root Cause

The dataset has 6 fault classes, but due to time-based splitting:
- **Train set**: Only classes [0, 2, 4, 5] present (4 classes)
- **Val set**: Only classes [0, 1] present (2 classes)
- **Test set**: Only classes [0, 3] present (2 classes)

When `sklearn.metrics.classification_report` and related functions were called without explicit `labels` parameter, they only computed metrics for classes present in the predictions, causing a mismatch with the 6 class names.

## Solution

Added explicit `labels` parameter to all metric computation functions in:
1. **`utils/evaluator.py`**
2. **`utils/visualizer.py`**

### Changes Made

#### 1. evaluator.py
```python
# Define all possible labels
all_labels = list(range(self.n_classes))

# Pass labels to all metric functions
precision_per_class = precision_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
recall_per_class = recall_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
f1_per_class = f1_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=all_labels)
report = classification_report(y_true, y_pred, labels=all_labels, target_names=self.class_names, zero_division=0)
```

#### 2. visualizer.py

**plot_confusion_matrix():**
```python
n_classes = len(class_names)
all_labels = list(range(n_classes))
cm = confusion_matrix(y_true, y_pred, labels=all_labels)
```

**plot_classification_report():**
```python
n_classes = len(class_names)
all_labels = list(range(n_classes))
precision = precision_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
recall = recall_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
f1 = f1_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)
```

## Verification

Created `test_evaluation_fix.py` to verify the fix works correctly with missing classes:

**Test Scenario:**
- 6 total classes expected
- Only 4 classes present in data [0, 2, 4, 5]
- Classes 1 and 3 completely absent

**Result:** ✅ SUCCESS
- Evaluation completes without errors
- Confusion matrix is 6x6 (includes all classes)
- Missing classes show 0.00% metrics (expected behavior)
- Classification report includes all 6 classes with 0 support for missing ones

## Impact

### Before Fix
- Pipeline crashed with `ValueError` during evaluation
- Could not complete training with time-based splits
- Users unable to run prediction experiments

### After Fix
- ✅ Pipeline completes successfully
- ✅ Handles missing classes gracefully
- ✅ Produces correct 6x6 confusion matrices
- ✅ Shows 0 metrics for missing classes (accurate representation)
- ✅ Allows time-based splitting without errors

## Important Notes

### Why Time-Based Splits?

Time-based splitting is **CRITICAL** for temporal prediction:
- Prevents data leakage (future information used for past predictions)
- Mimics real-world deployment (model trained on past, tested on future)
- Required for valid temporal prediction evaluation

### Why Missing Classes Occur?

With imbalanced datasets (11,875 "No fault" vs 125 samples per fault):
- Different faults occur at different times
- Time-based splits naturally separate classes
- This is **expected behavior**, not a bug

### Correct Handling

The fix ensures:
1. All 6 classes always included in metrics
2. Missing classes show 0% performance (truthful)
3. Macro-averaged metrics account for all classes
4. Confusion matrices maintain consistent 6x6 shape

## Testing

### Quick Test
```bash
cd "d:\induction motor faults\DL_Prediction"
python test_evaluation_fix.py
```

### Full Pipeline Test
```bash
python main.py --models tcn --window 32 --horizon 5 --epochs 10 --batch_size 64
```

## Files Modified

1. `utils/evaluator.py` - Added `labels` parameter to all metric functions
2. `utils/visualizer.py` - Added `labels` parameter to confusion matrix and classification report plots
3. `test_evaluation_fix.py` - Created verification test (NEW)

## Status

✅ **FIXED** - Pipeline now handles missing classes correctly in time-based splits.

---

**Date**: January 11, 2026  
**Issue**: ValueError with missing classes in time-based splits  
**Fix**: Added explicit labels parameter to all sklearn metric functions  
**Verification**: Tested with simulated missing classes - working correctly
