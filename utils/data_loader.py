"""
Data loading and preprocessing utilities.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_and_preprocess_data(data_path, test_size=0.2, val_size=0.1, random_state=42, verbose=1):
    """
    Load and preprocess the fault detection dataset.
    
    Args:
        data_path: Path to CSV file
        test_size: Ratio for test set
        val_size: Ratio for validation set (from train set)
        random_state: Random seed
        verbose: Verbosity level
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, label_encoder
    """
    # Load data
    df = pd.read_csv(data_path)
    
    if verbose:
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"\nFault distribution:")
        print(df['Fault'].value_counts())
        print()
    
    # Separate features and labels
    X = df.drop(['Fault'], axis=1).values
    y = df['Fault'].values
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split into train and test
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    
    # Split train into train and validation
    val_size_adjusted = val_size / (1 - test_size)  # Adjust validation size
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_size_adjusted, 
        random_state=random_state, stratify=y_train_full
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    return X_train, X_val, X_test, y_train, y_val, y_test, label_encoder
