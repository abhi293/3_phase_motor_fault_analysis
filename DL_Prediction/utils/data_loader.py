"""
Data Loading and Preprocessing for Future Fault Prediction

This module implements sliding window construction and time-shifted labeling
to transform classification data into a temporal prediction problem:
  - Input: past current sequences (window of W samples)
  - Output: fault class Δ steps in the future
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class TemporalDataLoader:
    """
    Prepares data for future fault class prediction using sliding windows
    and time-shifted labels.
    
    Key Concept:
        X(t) = [currents from t-W+1 to t] → y(t+Δ) = fault class at future time
    """
    
    def __init__(self, 
                 window_length=64,
                 prediction_horizon=10,
                 stride=1,
                 reset_at_fault_transition=True):
        """
        Initialize the temporal data loader.
        
        Args:
            window_length (int): W - number of past samples to use (32, 64, or 128)
            prediction_horizon (int): Δ - how many steps ahead to predict (5, 10, or 20)
            stride (int): step size between consecutive windows (1 = all possible windows)
            reset_at_fault_transition (bool): whether to avoid windows crossing fault boundaries
        """
        self.window_length = window_length
        self.prediction_horizon = prediction_horizon
        self.stride = stride
        self.reset_at_fault_transition = reset_at_fault_transition
        
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = ['Ir', 'Iy', 'Ib']
        self.target_column = 'Fault'
        
        # Statistics
        self.n_classes = None
        self.class_names = None
        self.original_samples = None
        self.windowed_samples = None
        
    def load_and_prepare(self, filepath, test_size=0.15, val_size=0.15):
        """
        Main pipeline: load → normalize → create windows → time-shift labels → split
        
        Args:
            filepath: path to CSV file
            test_size: fraction for test set (last 15% by time)
            val_size: fraction for validation set (next 15% by time)
            
        Returns:
            Dictionary containing:
                - X_train, X_val, X_test: temporal sequences (N, W, 3)
                - y_train, y_val, y_test: future fault labels (N,)
                - train_indices, val_indices, test_indices: original row indices
        """
        print(f"\n{'='*80}")
        print("FUTURE FAULT PREDICTION DATA PREPARATION")
        print(f"{'='*80}")
        
        # Step 1: Load raw data
        print(f"\n[1/5] Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        self.original_samples = len(df)
        print(f"   [OK] Loaded {self.original_samples} samples")
        print(f"   [OK] Features: {self.feature_columns}")
        print(f"   [OK] Target: {self.target_column}")
        
        # Step 2: Encode labels
        print(f"\n[2/5] Encoding fault labels...")
        df['Fault_Encoded'] = self.label_encoder.fit_transform(df[self.target_column])
        self.n_classes = len(self.label_encoder.classes_)
        self.class_names = self.label_encoder.classes_
        print(f"   [OK] Number of fault classes: {self.n_classes}")
        for i, name in enumerate(self.class_names):
            count = np.sum(df['Fault_Encoded'] == i)
            print(f"      Class {i}: {name:<30} ({count:>6} samples)")
        
        # Step 3: Normalize current features
        print(f"\n[3/5] Normalizing current signals...")
        currents = df[self.feature_columns].values
        currents_normalized = self.scaler.fit_transform(currents)
        print(f"   [OK] Applied StandardScaler (mean=0, std=1)")
        
        # Step 4: Create sliding windows with time-shifted labels
        print(f"\n[4/5] Creating temporal windows...")
        print(f"   • Window length (W): {self.window_length} samples")
        print(f"   • Prediction horizon (Δ): {self.prediction_horizon} samples")
        print(f"   • Stride: {self.stride}")
        print(f"   • Reset at fault transitions: {self.reset_at_fault_transition}")
        
        X_windows, y_labels, indices = self._create_windows(
            currents_normalized,
            df['Fault_Encoded'].values,
            df[self.target_column].values
        )
        
        self.windowed_samples = len(X_windows)
        print(f"   [OK] Generated {self.windowed_samples} temporal sequences")
        print(f"   [OK] Input shape: {X_windows.shape} (samples, window_length, features)")
        print(f"   [OK] Output shape: {y_labels.shape} (samples,)")
        print(f"   [OK] Retention rate: {100*self.windowed_samples/self.original_samples:.2f}%")
        
        # Step 5: Stratified split (ensures all classes in all splits!)
        print(f"\n[5/5] Splitting data with stratification...")
        print(f"   • Train: {int((1-test_size-val_size)*100)}% (stratified by fault class)")
        print(f"   • Validation: {int(val_size*100)}% (stratified by fault class)")
        print(f"   • Test: {int(test_size*100)}% (stratified by fault class)")
        
        from sklearn.model_selection import train_test_split
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test, idx_temp, test_indices = train_test_split(
            X_windows, y_labels, indices,
            test_size=test_size,
            stratify=y_labels,
            random_state=42
        )
        
        # Second split: separate train and validation from remaining data
        val_ratio = val_size / (1 - test_size)  # Adjust val size for remaining data
        X_train, X_val, y_train, y_val, train_indices, val_indices = train_test_split(
            X_temp, y_temp, idx_temp,
            test_size=val_ratio,
            stratify=y_temp,
            random_state=42
        )
        
        print(f"   [OK] Train set: {len(X_train)} sequences")
        print(f"   [OK] Validation set: {len(X_val)} sequences")
        print(f"   [OK] Test set: {len(X_test)} sequences")
        
        # Print class distribution per split
        print(f"\n   Class distribution:")
        for split_name, y_split in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
            dist = [np.sum(y_split == i) for i in range(self.n_classes)]
            print(f"   {split_name:>10}: {dist}")
        
        print(f"\n{'='*80}")
        print("[OK] DATA PREPARATION COMPLETE - READY FOR TEMPORAL PREDICTION")
        print(f"{'='*80}\n")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_indices': test_indices,
            'n_classes': self.n_classes,
            'class_names': self.class_names,
            'input_shape': X_train.shape[1:]  # (window_length, n_features)
        }
    
    def _create_windows(self, currents, labels_encoded, labels_original):
        """
        Core windowing algorithm with time-shifted labeling.
        
        Algorithm:
            For each valid position t:
                1. Input: currents[t-W+1:t+1] (past W samples)
                2. Label: labels[t+Δ] (future fault class)
                3. Skip if window crosses fault boundary (optional)
        
        Returns:
            X_windows: (N, W, 3) array of input sequences
            y_labels: (N,) array of future fault labels
            indices: (N,) array of original row indices
        """
        X_windows = []
        y_labels = []
        indices = []
        
        # Maximum valid starting position (must have future label)
        max_idx = len(currents) - self.prediction_horizon
        
        t = self.window_length - 1  # First valid window end position
        
        while t < max_idx:
            window_start = t - self.window_length + 1
            window_end = t + 1
            future_idx = t + self.prediction_horizon
            
            # Check if window is valid
            valid = True
            
            # Optional: avoid crossing fault boundaries
            if self.reset_at_fault_transition:
                window_labels = labels_encoded[window_start:window_end]
                if len(np.unique(window_labels)) > 1:
                    # Window crosses fault boundary - skip it
                    valid = False
                    # Jump to next fault region
                    t += 1
                    continue
            
            if valid:
                # Extract window
                window = currents[window_start:window_end]
                
                # Get future label
                future_label = labels_encoded[future_idx]
                
                X_windows.append(window)
                y_labels.append(future_label)
                indices.append(t)
                
                t += self.stride
            else:
                t += 1
        
        return np.array(X_windows), np.array(y_labels), np.array(indices)
    
    def get_dataset_info(self):
        """Return dataset statistics as dictionary."""
        return {
            'window_length': self.window_length,
            'prediction_horizon': self.prediction_horizon,
            'stride': self.stride,
            'n_classes': self.n_classes,
            'class_names': list(self.class_names),
            'original_samples': self.original_samples,
            'windowed_samples': self.windowed_samples,
            'retention_rate': self.windowed_samples / self.original_samples if self.original_samples else 0
        }


def load_data(filepath, 
              window_length=64,
              prediction_horizon=10,
              stride=1,
              test_size=0.15,
              val_size=0.15,
              reset_at_fault_transition=True):
    """
    Convenience function for loading and preparing temporal prediction data.
    
    Args:
        filepath: path to CSV with columns [Time, Ir, Iy, Ib, Fault]
        window_length: number of past samples to use (W)
        prediction_horizon: steps ahead to predict (Δ)
        stride: step between windows
        test_size: fraction for test set
        val_size: fraction for validation set
        reset_at_fault_transition: avoid windows crossing fault boundaries
        
    Returns:
        data_dict: dictionary with train/val/test splits and metadata
        loader: TemporalDataLoader instance (for getting class names, etc.)
    """
    loader = TemporalDataLoader(
        window_length=window_length,
        prediction_horizon=prediction_horizon,
        stride=stride,
        reset_at_fault_transition=reset_at_fault_transition
    )
    
    data_dict = loader.load_and_prepare(filepath, test_size, val_size)
    
    return data_dict, loader


def load_data_for_lofeo(filepath,
                        window_length=64,
                        prediction_horizon=10,
                        stride=1,
                        reset_at_fault_transition=True,
                        min_event_length=10,
                        n_folds=None):
    """
    Load data for Leave-One-Fault-Event-Out cross-validation.
    
    This is the PROPER way to evaluate temporal fault prediction:
      - No temporal leakage
      - True deployment scenario
      - All classes available during training
    
    Args:
        filepath: path to CSV
        window_length: W - past samples
        prediction_horizon: Δ - future prediction steps
        stride: window stride
        reset_at_fault_transition: avoid crossing boundaries
        min_event_length: minimum samples for valid event
        n_folds: number of folds (None = all events)
        
    Returns:
        folds: list of fold dictionaries with train/test data
        loader: TemporalDataLoader instance
        event_stats: DataFrame with event statistics
    """
    from .event_based_split import (
        identify_fault_events,
        get_event_statistics,
        create_lofeo_folds,
        apply_lofeo_to_windows,
        print_lofeo_summary
    )
    
    # Load raw data
    print(f"\n{'='*80}")
    print("FUTURE FAULT PREDICTION DATA PREPARATION (EVENT-BASED)")
    print(f"{'='*80}\n")
    
    print(f"[1/6] Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"   [OK] Loaded {len(df)} samples")
    
    # Identify fault events
    print(f"\n[2/6] Identifying fault events...")
    df = identify_fault_events(df, label_column='Fault', min_event_length=min_event_length)
    event_stats = get_event_statistics(df, label_column='Fault')
    
    n_events = len(event_stats)
    print(f"   [OK] Identified {n_events} distinct fault events")
    print(f"\n   Event Statistics:")
    for _, row in event_stats.iterrows():
        print(f"     Event {row['event_id']:2d}: {row['fault_type']:25s} ({row['n_samples']:5d} samples)")
    
    # Create windowed data (but don't split yet)
    print(f"\n[3/6] Creating temporal windows...")
    loader = TemporalDataLoader(
        window_length=window_length,
        prediction_horizon=prediction_horizon,
        stride=stride,
        reset_at_fault_transition=reset_at_fault_transition
    )
    
    # Prepare windows from full dataset
    loader.label_encoder.fit(df['Fault'])
    loader.n_classes = len(loader.label_encoder.classes_)
    loader.class_names = loader.label_encoder.classes_
    
    df['Fault_Encoded'] = loader.label_encoder.transform(df['Fault'])
    currents = df[['Ir', 'Iy', 'Ib']].values
    currents_normalized = loader.scaler.fit_transform(currents)
    
    print(f"   • Window length (W): {window_length} samples")
    print(f"   • Prediction horizon (Δ): {prediction_horizon} samples")
    print(f"   • Stride: {stride}")
    
    X_windows, y_labels, window_indices = loader._create_windows(
        currents_normalized,
        df['Fault_Encoded'].values,
        df['Fault'].values
    )
    
    print(f"   [OK] Generated {len(X_windows)} temporal sequences")
    print(f"   [OK] Input shape: {X_windows.shape}")
    
    # Create LOFEO folds
    print(f"\n[4/6] Creating LOFEO cross-validation folds...")
    folds = create_lofeo_folds(df, label_column='Fault', n_folds=n_folds)
    print(f"   [OK] Created {len(folds)} folds")
    
    # Apply folds to windowed data
    print(f"\n[5/6] Applying folds to windowed data...")
    windowed_folds = apply_lofeo_to_windows(X_windows, y_labels, window_indices, folds)
    
    # Add metadata to each fold
    for fold in windowed_folds:
        fold['n_classes'] = loader.n_classes
        fold['class_names'] = list(loader.class_names)
        fold['input_shape'] = X_windows.shape[1:]
    
    print(f"   [OK] All folds prepared")
    
    # Print summary
    print(f"\n[6/6] LOFEO setup complete")
    print_lofeo_summary(windowed_folds, loader.class_names)
    
    print(f"\n{'='*80}")
    print("[OK] EVENT-BASED DATA PREPARATION COMPLETE")
    print(f"{'='*80}\n")
    
    return windowed_folds, loader, event_stats

