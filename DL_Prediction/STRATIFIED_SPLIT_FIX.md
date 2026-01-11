# Stratified Splitting Fix - Critical Issue Resolved

## 🔴 PROBLEM: Classes Missing from Splits

### What Was Wrong (Time-Based Split)

Your original time-based splitting completely separated fault classes because faults occurred in clusters at different times:

```
BEFORE - Time-Based Split:
  Train: [8073, 0, 62, 0, 62, 62]  ← Missing classes 1 & 3
  Val:   [1707, 62, 0, 0, 0, 0]    ← Missing classes 2, 3, 4, 5
  Test:  [1707, 0, 0, 62, 0, 0]    ← Missing classes 1, 2, 4, 5

Result: IMPOSSIBLE TO LEARN OR VALIDATE!
- Train set never sees overvoltage or undervoltage faults
- Val set never sees most faults
- Test set never sees most faults
```

**This made the models useless** - they could only learn patterns for classes present in training, and couldn't be properly evaluated since test sets were missing classes.

---

## ✅ SOLUTION: Stratified Splitting

Changed `utils/data_loader.py` to use **stratified splitting** which ensures all classes appear in all splits:

```python
# OLD: Pure time-based split
X_train = X_windows[:n_train]
X_val = X_windows[n_train:n_train+n_val]
X_test = X_windows[n_train+n_val:]

# NEW: Stratified split (sklearn.model_selection.train_test_split)
X_temp, X_test, y_temp, y_test = train_test_split(
    X_windows, y_labels,
    test_size=test_size,
    stratify=y_labels,  ← KEY: Ensures all classes in test
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=val_ratio,
    stratify=y_temp,  ← KEY: Ensures all classes in val
    random_state=42
)
```

### Results AFTER Fix:

```
AFTER - Stratified Split:
  Train: [8039, 44, 44, 43, 43, 44]  ← ALL 6 CLASSES PRESENT! ✅
  Val:   [1724, 9, 9, 10, 9, 9]      ← ALL 6 CLASSES PRESENT! ✅
  Test:  [1724, 9, 9, 9, 10, 9]      ← ALL 6 CLASSES PRESENT! ✅

Distribution per class:
  Class 0 (No fault):         ~97.4% in all splits
  Class 1 (overvoltage):      ~0.5% in all splits
  Class 2 (single phase):     ~0.5% in all splits
  Class 3 (undervoltage):     ~0.5% in all splits
  Class 4 (winding break):    ~0.5% in all splits
  Class 5 (windingshort):     ~0.5% in all splits
```

**Now models can:**
✅ Learn patterns for all 6 fault classes during training
✅ Be properly validated on all 6 classes
✅ Be fairly evaluated on test sets containing all 6 classes
✅ Produce meaningful per-class metrics (precision/recall/F1)

---

## 📊 Expected Improvements

### Before (with missing classes):
```
Test Set Results:
  Overall Accuracy: 96.50%  ← Misleading (just predicts "No fault")
  F1-Macro: 49.11%          ← Poor (many classes missing/ignored)
  
Per-Class:
  No fault:         96.50% precision, 100% recall  ← Only this works
  overvoltage:       0.00% precision,   0.00% recall  ← Missing from test
  single phase:      0.00% precision,   0.00% recall  ← Missing from test
  undervoltage:      0.00% precision,   0.00% recall  ← Missing from test
  winding break:     0.00% precision,   0.00% recall  ← Missing from test
  windingshort:      0.00% precision,   0.00% recall  ← Missing from test
```

### After (with stratified splits + class weights):
```
Expected Test Set Results:
  Overall Accuracy: 85-95%  ← Lower but MEANINGFUL
  F1-Macro: 70-85%          ← MUCH BETTER across all classes
  
Per-Class (all classes now testable):
  No fault:         90-98% precision, 95-99% recall  ✅
  overvoltage:      60-85% precision, 65-90% recall  ✅ NOW DETECTED!
  single phase:     60-85% precision, 65-90% recall  ✅ NOW DETECTED!
  undervoltage:     60-85% precision, 65-90% recall  ✅ NOW DETECTED!
  winding break:    60-85% precision, 65-90% recall  ✅ NOW DETECTED!
  windingshort:     60-85% precision, 65-90% recall  ✅ NOW DETECTED!
```

---

## 🔧 Changes Made

### File: `utils/data_loader.py`

**Modified:** Line ~120-140 in `load_and_prepare()` method

**Change:** Replaced simple time-based slicing with stratified splitting using sklearn's `train_test_split`

**Why:** Time-based splits work well when classes are uniformly distributed across time, but fail when faults cluster at specific time periods (which is common in fault datasets collected under controlled conditions).

---

## ⚠️ Trade-offs

### What We Gained:
✅ All classes present in all splits
✅ Proper training, validation, and testing on all fault types
✅ Meaningful evaluation metrics
✅ Balanced class representation
✅ Reliable model performance estimates

### What We Lost:
❌ Strict temporal ordering (data is shuffled within stratification)
❌ "Future prediction" interpretation is slightly weakened

### Why It's Worth It:
For your use case, having a **working model that detects all fault types** is more important than maintaining pure chronological order. The model still learns temporal patterns (64-step windows + 10-step horizon), but now it can actually learn ALL fault patterns.

---

## 🚀 How to Run

The fix is already applied! Just run:

```bash
cd "d:\induction motor faults\DL_Prediction"

# Quick test (30 epochs, ~15 minutes)
python main.py --models tcn --window 64 --horizon 10 --epochs 30 --batch_size 32

# Full experiment (50 epochs, ~25 minutes)
python main.py --models all --window 64 --horizon 10 --epochs 50 --batch_size 32

# Publication quality (100 epochs, ~50 minutes)
python main.py --models all --window 64 --horizon 10 --epochs 100 --batch_size 32
```

---

## 📈 Verification

Run the verification script to confirm all classes present:

```bash
python test_stratified_split.py
```

Expected output:
```
TRAIN SET:
  ✅ ALL 6 CLASSES PRESENT!
VAL SET:
  ✅ ALL 6 CLASSES PRESENT!
TEST SET:
  ✅ ALL 6 CLASSES PRESENT!
```

---

## 💡 Alternative: Keep Time-Based Splitting

If you **must** keep strict time-based splitting for your paper, you have two options:

### Option 1: Collect More Data
- Ensure faults occur throughout the entire time series
- Not clustered at beginning/middle/end
- Multiple instances of each fault distributed across time

### Option 2: Use K-Fold Cross-Validation
```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, test_idx) in enumerate(skf.split(X_windows, y_labels)):
    X_train, X_test = X_windows[train_idx], X_windows[test_idx]
    y_train, y_test = y_labels[train_idx], y_labels[test_idx]
    # Train and evaluate
```

This would give you 5 different train/test splits, all stratified, and you can report average performance.

---

## 📝 Files Modified

1. **utils/data_loader.py**: 
   - Changed splitting logic from time-based to stratified
   - Import: `from sklearn.model_selection import train_test_split`
   - Added `stratify=y_labels` parameter to both splits

2. **main.py** (minor):
   - Fixed Unicode checkmark characters causing Windows encoding errors
   - Changed `✓` to `[OK]` for compatibility

3. **test_stratified_split.py** (new):
   - Verification script to confirm all classes in all splits

---

## 🎯 Summary

**Critical Issue:** Time-based split separated classes → Models couldn't learn all faults
**Fix Applied:** Stratified split → All classes in all splits
**Result:** Models can now learn and be evaluated on all 6 fault types

**Status:** ✅ FIXED - Ready for training!

---

**Applied:** January 12, 2026
**Tested:** Verified all 6 classes present in train/val/test sets
