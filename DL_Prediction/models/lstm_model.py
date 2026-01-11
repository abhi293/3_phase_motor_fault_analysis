"""
LSTM (Long Short-Term Memory) for Future Fault Prediction

LSTM serves as the BASELINE temporal predictor for comparison.

Key characteristics:
  - Recurrent architecture with memory cells
  - Handles long-term dependencies via gates
  - Standard choice in temporal prediction literature
  - Slower to train than TCN but well-established

This model acts as the "conventional approach" benchmark.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import os
import json
import warnings
warnings.filterwarnings('ignore')


class LSTMModel:
    """
    LSTM network for future fault class prediction.
    
    Purpose: Baseline temporal predictor for comparison with TCN.
    
    Architecture:
      Input (W, 3) → LSTM layers → Dense → Softmax (n_classes)
    """
    
    def __init__(self,
                 input_shape,
                 n_classes,
                 lstm_units=[128, 64],
                 dropout_rate=0.3,
                 recurrent_dropout=0.2,
                 dense_units=64,
                 learning_rate=0.001):
        """
        Initialize LSTM model.
        
        Args:
            input_shape: (window_length, n_features) e.g., (64, 3)
            n_classes: number of fault classes
            lstm_units: list of LSTM layer sizes
            dropout_rate: dropout after LSTM layers
            recurrent_dropout: dropout for recurrent connections
            dense_units: units in dense layer before output
            learning_rate: optimizer learning rate
        """
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.lstm_units = lstm_units if isinstance(lstm_units, list) else [lstm_units]
        self.dropout_rate = dropout_rate
        self.recurrent_dropout = recurrent_dropout
        self.dense_units = dense_units
        self.learning_rate = learning_rate
        
        self.model = None
        self.history = None
        
        # Build model
        self._build_model()
    
    def _build_model(self):
        """Construct LSTM architecture."""
        # Input layer
        inputs = layers.Input(shape=self.input_shape, name='input_sequence')
        
        # Stack of LSTM layers
        x = inputs
        for i, units in enumerate(self.lstm_units):
            return_sequences = (i < len(self.lstm_units) - 1)  # Last LSTM doesn't return sequences
            x = layers.LSTM(
                units=units,
                return_sequences=return_sequences,
                dropout=self.dropout_rate,
                recurrent_dropout=self.recurrent_dropout,
                name=f'lstm_{i+1}'
            )(x)
        
        # Dense layers for classification
        x = layers.Dense(self.dense_units, activation='relu', name='dense_1')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout_final')(x)
        
        # Output layer
        outputs = layers.Dense(self.n_classes, activation='softmax', name='output')(x)
        
        # Create model
        self.model = Model(inputs=inputs, outputs=outputs, name='LSTM_FaultPredictor')
        
        # Compile
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\n{'='*80}")
        print("LSTM MODEL ARCHITECTURE")
        print(f"{'='*80}")
        self.model.summary()
        print(f"{'='*80}\n")
    
    def train(self, X_train, y_train, X_val, y_val,
              epochs=50, batch_size=32, verbose=1,
              early_stopping_patience=10,
              reduce_lr_patience=5, class_weight=None):
        """
        Train LSTM model with validation monitoring.
        
        Args:
            X_train: training sequences (N, W, 3)
            y_train: training labels (N,)
            X_val: validation sequences
            y_val: validation labels
            epochs: maximum training epochs
            batch_size: batch size
            verbose: verbosity level
            early_stopping_patience: epochs to wait before early stopping
            reduce_lr_patience: epochs to wait before reducing learning rate
            
        Returns:
            Training history dictionary
        """
        print(f"\n{'='*80}")
        print("TRAINING LSTM MODEL")
        print(f"{'='*80}")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Epochs: {epochs}, Batch size: {batch_size}")
        print(f"{'='*80}\n")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=reduce_lr_patience,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Train
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=verbose
        )
        
        self.history = history.history
        
        print(f"\n{'='*80}")
        print("✓ TRAINING COMPLETE")
        print(f"{'='*80}")
        print(f"Best val_loss: {min(self.history['val_loss']):.4f}")
        print(f"Best val_accuracy: {max(self.history['val_accuracy']):.4f}")
        print(f"{'='*80}\n")
        
        return self.history
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X, y, verbose=0):
        """Evaluate model."""
        return self.model.evaluate(X, y, verbose=verbose)
    
    def save(self, filepath):
        """Save model to file."""
        model_path = f"{filepath}.keras"
        self.model.save(model_path)
        
        config = {
            'input_shape': self.input_shape,
            'n_classes': self.n_classes,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate,
            'recurrent_dropout': self.recurrent_dropout,
            'dense_units': self.dense_units,
            'learning_rate': self.learning_rate
        }
        config_path = f"{filepath}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
        
        if self.history is not None:
            history_path = f"{filepath}_history.json"
            with open(history_path, 'w') as f:
                history_json = {k: [float(v) for v in vals] for k, vals in self.history.items()}
                json.dump(history_json, f, indent=4)
        
        print(f"   ✓ Saved LSTM model: {model_path}")
    
    @classmethod
    def load(cls, filepath):
        """Load model from file."""
        config_path = f"{filepath}_config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        instance = cls(**config)
        model_path = f"{filepath}.keras"
        instance.model = keras.models.load_model(model_path)
        
        history_path = f"{filepath}_history.json"
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                instance.history = json.load(f)
        
        print(f"   ✓ Loaded LSTM model from {model_path}")
        return instance
    
    def get_config(self):
        """Return model configuration."""
        return {
            'model_name': 'LSTM',
            'input_shape': self.input_shape,
            'n_classes': self.n_classes,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate,
            'recurrent_dropout': self.recurrent_dropout,
            'dense_units': self.dense_units,
            'learning_rate': self.learning_rate,
            'total_parameters': self.model.count_params() if self.model else 0
        }


def create_lstm_model(input_shape, n_classes, **kwargs):
    """Convenience function to create LSTM model."""
    return LSTMModel(input_shape, n_classes, **kwargs)
