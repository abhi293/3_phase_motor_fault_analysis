"""
Event-Based Data Splitting for True Deployment Evaluation

This module implements Leave-One-Fault-Event-Out (LOFEO) cross-validation
to ensure:
  - No temporal leakage between train and test
  - All fault classes available during training
  - Realistic deployment scenario (predicting completely unseen fault episodes)

Key Difference from Stratified Split:
  - Stratified: Windows from same fault event in train AND test → temporal leakage
  - LOFEO: Entire fault events held out → true out-of-sample prediction
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict


def identify_fault_events(df: pd.DataFrame, 
                          label_column: str = 'Fault',
                          min_event_length: int = 10) -> pd.DataFrame:
    """
    Identify distinct fault events (episodes) in the data.
    
    A fault event is a continuous sequence of the same fault type.
    Transitions create new events.
    
    Args:
        df: DataFrame with fault labels
        label_column: name of fault label column
        min_event_length: minimum samples to be considered a valid event
        
    Returns:
        DataFrame with added 'event_id' column
    """
    df = df.copy()
    
    # Detect transitions (where fault type changes)
    transitions = (df[label_column] != df[label_column].shift(1)).astype(int)
    
    # Assign event ID (cumulative sum of transitions)
    df['event_id'] = transitions.cumsum()
    
    # Filter out very short events (likely noise/transitions)
    event_lengths = df.groupby('event_id').size()
    valid_events = event_lengths[event_lengths >= min_event_length].index
    df = df[df['event_id'].isin(valid_events)].copy()
    
    # Reassign consecutive event IDs
    df['event_id'] = pd.factorize(df['event_id'])[0]
    
    return df


def get_event_statistics(df: pd.DataFrame,
                         label_column: str = 'Fault',
                         event_id_column: str = 'event_id') -> pd.DataFrame:
    """
    Get statistics about fault events in the dataset.
    
    Returns:
        DataFrame with event statistics
    """
    stats = []
    
    for event_id in sorted(df[event_id_column].unique()):
        event_data = df[df[event_id_column] == event_id]
        fault_type = event_data[label_column].iloc[0]
        
        stats.append({
            'event_id': event_id,
            'fault_type': fault_type,
            'n_samples': len(event_data),
            'start_idx': event_data.index[0],
            'end_idx': event_data.index[-1]
        })
    
    return pd.DataFrame(stats)


def create_lofeo_folds(df: pd.DataFrame,
                       label_column: str = 'Fault',
                       event_id_column: str = 'event_id',
                       n_folds: int = None) -> List[Dict]:
    """
    Create Leave-One-Fault-Event-Out cross-validation folds.
    
    Each fold:
      - Test: One complete fault event
      - Train: All other fault events
      
    This ensures:
      - No temporal leakage
      - All classes present in training (from other events)
      - True deployment scenario
    
    Args:
        df: DataFrame with event_id column
        label_column: fault label column name
        event_id_column: event ID column name
        n_folds: number of folds (default: all fault events)
        
    Returns:
        List of fold dictionaries with train/test indices and metadata
    """
    # Get event statistics
    event_stats = get_event_statistics(df, label_column, event_id_column)
    
    # Group events by fault type
    events_by_fault = {}
    for _, row in event_stats.iterrows():
        fault = row['fault_type']
        if fault not in events_by_fault:
            events_by_fault[fault] = []
        events_by_fault[fault].append(row['event_id'])
    
    # Create folds - one per fault event
    folds = []
    all_event_ids = sorted(df[event_id_column].unique())
    
    # If n_folds specified, select representative events
    if n_folds is not None:
        # Select n_folds events, trying to balance across fault types
        selected_events = []
        events_per_fault = max(1, n_folds // len(events_by_fault))
        
        for fault_type, event_list in events_by_fault.items():
            # Select up to events_per_fault from this fault type
            selected = event_list[:min(events_per_fault, len(event_list))]
            selected_events.extend(selected)
        
        # If we haven't reached n_folds, add more
        if len(selected_events) < n_folds:
            remaining = n_folds - len(selected_events)
            all_events_flat = [e for events in events_by_fault.values() for e in events]
            unselected = [e for e in all_events_flat if e not in selected_events]
            selected_events.extend(unselected[:remaining])
        
        all_event_ids = sorted(selected_events)
    
    for test_event_id in all_event_ids:
        # Get test indices (this entire event)
        test_mask = df[event_id_column] == test_event_id
        test_indices = df[test_mask].index.tolist()
        
        # Get train indices (all other events)
        train_mask = df[event_id_column] != test_event_id
        train_indices = df[train_mask].index.tolist()
        
        # Get test event info
        test_event_info = event_stats[event_stats['event_id'] == test_event_id].iloc[0]
        
        # Get class distribution in train/test
        train_labels = df.loc[train_indices, label_column].values
        test_labels = df.loc[test_indices, label_column].values
        
        fold = {
            'fold_id': len(folds),
            'test_event_id': test_event_id,
            'test_fault_type': test_event_info['fault_type'],
            'test_event_length': test_event_info['n_samples'],
            'train_indices': train_indices,
            'test_indices': test_indices,
            'train_classes': np.unique(train_labels).tolist(),
            'test_classes': np.unique(test_labels).tolist(),
            'n_train': len(train_indices),
            'n_test': len(test_indices)
        }
        
        folds.append(fold)
    
    return folds


def print_lofeo_summary(folds: List[Dict], class_names: List[str]):
    """
    Print summary of LOFEO cross-validation setup.
    
    Args:
        folds: list of fold dictionaries
        class_names: list of fault class names
    """
    print(f"\n{'='*80}")
    print("LEAVE-ONE-FAULT-EVENT-OUT (LOFEO) CROSS-VALIDATION")
    print(f"{'='*80}")
    print(f"Total folds: {len(folds)}")
    print(f"\nStrategy: Hold out one complete fault event per fold")
    print(f"  → Train on all other fault events")
    print(f"  → Test on held-out fault event")
    print(f"  → Ensures NO temporal leakage")
    print(f"  → Simulates real deployment scenario")
    
    print(f"\n{'='*80}")
    print("FOLD SUMMARY")
    print(f"{'='*80}")
    
    for fold in folds:
        fold_id = fold['fold_id']
        test_event = fold['test_event_id']
        test_fault = fold['test_fault_type']
        test_len = fold['test_event_length']
        n_train = fold['n_train']
        n_test = fold['n_test']
        
        print(f"\nFold {fold_id + 1}:")
        print(f"  Test Event: Event #{test_event} ({test_fault})")
        print(f"    - Event length: {test_len} samples")
        print(f"    - Test windows: {n_test}")
        print(f"  Train: All other events")
        print(f"    - Train windows: {n_train}")
        print(f"    - Classes in train: {sorted(fold['train_classes'])}")
        print(f"    - Classes in test: {sorted(fold['test_classes'])}")
        
        # Check if all classes present in training
        missing_classes = set(fold['test_classes']) - set(fold['train_classes'])
        if missing_classes:
            print(f"    ⚠️  WARNING: Test class not in training: {missing_classes}")
        else:
            print(f"    ✅ Test class present in training")
    
    print(f"\n{'='*80}")


def apply_lofeo_to_windows(X_windows: np.ndarray,
                           y_labels: np.ndarray,
                           original_indices: np.ndarray,
                           folds: List[Dict]) -> List[Dict]:
    """
    Apply LOFEO fold definitions to windowed data.
    
    Maps original data indices to window indices.
    
    Args:
        X_windows: windowed features (N, W, F)
        y_labels: windowed labels (N,)
        original_indices: original row indices for each window (N,)
        folds: fold definitions from create_lofeo_folds()
        
    Returns:
        List of fold dictionaries with X_train, X_test, y_train, y_test
    """
    windowed_folds = []
    
    for fold in folds:
        # Find window indices that belong to train/test original indices
        train_orig_idx = set(fold['train_indices'])
        test_orig_idx = set(fold['test_indices'])
        
        train_window_mask = np.array([idx in train_orig_idx for idx in original_indices])
        test_window_mask = np.array([idx in test_orig_idx for idx in original_indices])
        
        # Get unique classes in train/test
        train_classes = list(np.unique(y_labels[train_window_mask]))
        test_classes = list(np.unique(y_labels[test_window_mask]))
        
        windowed_fold = {
            'fold_id': fold['fold_id'],
            'test_event_id': fold['test_event_id'],
            'test_fault_type': fold['test_fault_type'],
            'test_event_length': fold['test_event_length'],  # Copy metadata
            'X_train': X_windows[train_window_mask],
            'y_train': y_labels[train_window_mask],
            'X_test': X_windows[test_window_mask],
            'y_test': y_labels[test_window_mask],
            'n_train': np.sum(train_window_mask),
            'n_test': np.sum(test_window_mask),
            'train_classes': train_classes,
            'test_classes': test_classes
        }
        
        windowed_folds.append(windowed_fold)
    
    return windowed_folds
