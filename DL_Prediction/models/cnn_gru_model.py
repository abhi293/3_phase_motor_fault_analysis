"""
CNN-GRU Hybrid for Future Fault Prediction

Combines CNN for local pattern extraction with GRU for temporal modeling.

Key characteristics:
  - CNN captures local distortions/transients in current signals
  - GRU models long-term temporal dependencies
  - Strong for problems where both local and global patterns matter
  - Useful when fault precursors are subtle

Architecture flow:
  Input → CNN (extract local features) → GRU (temporal modeling) → Dense → Softmax
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import os
import json
import warnings
warnings.filterwarnings('ignore')


class CNNGRUModel:
    """
    CNN-GRU Hybrid for future fault class prediction.
    
    Purpose: Capture both local patterns (CNN) and temporal dynamics (GRU).
    
    Architecture:
      Input (W, 3) → Conv1D blocks → GRU layers → Dense → Softmax (n_classes)
    """
    
    def __init__(self,
                 input_shape,
                 n_classes,
                 conv_filters=[64, 128],
                 conv_kernel_size=3,
                 pool_size=2,
                 gru_units=[128, 64],
                 dropout_rate=0.3,
                 recurrent_dropout=0.2,
                 dense_units=64,
                 learning_rate=0.001):
        """
        Initialize CNN-GRU hybrid model.
        
        Args:
            input_shape: (window_length, n_features) e.g., (64, 3)
            n_classes: number of fault classes
            conv_filters: list of filter counts for Conv1D layers
            conv_kernel_size: kernel size for convolutions
            pool_size: pooling size after CNN blocks
            gru_units: list of GRU layer sizes
            dropout_rate: dropout rate
            recurrent_dropout: recurrent dropout for GRU
            dense_units: units in dense layer before output
            learning_rate: optimizer learning rate
        """
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.conv_filters = conv_filters if isinstance(conv_filters, list) else [conv_filters]
        self.conv_kernel_size = conv_kernel_size
        self.pool_size = pool_size
        self.gru_units = gru_units if isinstance(gru_units, list) else [gru_units]
        self.dropout_rate = dropout_rate
        self.recurrent_dropout = recurrent_dropout
        self.dense_units = dense_units
        self.learning_rate = learning_rate
        
        self.model = None
        self.history = None
        
        # Build model
        self._build_model()
    
    def _build_model(self):
        """Construct CNN-GRU hybrid architecture."""
        # Input layer
        inputs = layers.Input(shape=self.input_shape, name='input_sequence')
        
        # CNN blocks for local feature extraction
        x = inputs
        for i, filters in enumerate(self.conv_filters):
            x = layers.Conv1D(
                filters=filters,
                kernel_size=self.conv_kernel_size,
                padding='same',
                activation='relu',
                name=f'conv1d_{i+1}'
            )(x)
            x = layers.BatchNormalization(name=f'bn_conv_{i+1}')(x)
            x = layers.Dropout(self.dropout_rate, name=f'dropout_conv_{i+1}')(x)
            
            # Pooling to reduce temporal dimension
            if i < len(self.conv_filters) - 1:  # Don't pool after last conv
                x = layers.MaxPooling1D(pool_size=self.pool_size, name=f'pool_{i+1}')(x)
        
        # GRU blocks for temporal modeling
        for i, units in enumerate(self.gru_units):
            return_sequences = (i < len(self.gru_units) - 1)
            x = layers.GRU(
                units=units,
                return_sequences=return_sequences,
                dropout=self.dropout_rate,
                recurrent_dropout=self.recurrent_dropout,
                name=f'gru_{i+1}'
            )(x)
        
        # Dense layers for classification
        x = layers.Dense(self.dense_units, activation='relu', name='dense_1')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout_final')(x)
        
        # Output layer
        outputs = layers.Dense(self.n_classes, activation='softmax', name='output')(x)
        
        # Create model
        self.model = Model(inputs=inputs, outputs=outputs, name='CNN_GRU_FaultPredictor')
        
        # Compile
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\n{'='*80}")
        print("CNN-GRU HYBRID MODEL ARCHITECTURE")
        print(f"{'='*80}")
        self.model.summary()
        print(f"{'='*80}\n")
    
    def train(self, X_train, y_train, X_val, y_val,
              epochs=50, batch_size=32, verbose=1,
              early_stopping_patience=10,
              reduce_lr_patience=5, class_weight=None):
        """Train CNN-GRU model with validation monitoring."""
        print(f"\n{'='*80}")
        print("TRAINING CNN-GRU MODEL")
        print(f"{'='*80}")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Epochs: {epochs}, Batch size: {batch_size}")
        print(f"{'='*80}\n")
        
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
            'conv_filters': self.conv_filters,
            'conv_kernel_size': self.conv_kernel_size,
            'pool_size': self.pool_size,
            'gru_units': self.gru_units,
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
        
        print(f"   ✓ Saved CNN-GRU model: {model_path}")
    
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
        
        print(f"   ✓ Loaded CNN-GRU model from {model_path}")
        return instance
    
    def get_config(self):
        """Return model configuration."""
        return {
            'model_name': 'CNN-GRU',
            'input_shape': self.input_shape,
            'n_classes': self.n_classes,
            'conv_filters': self.conv_filters,
            'conv_kernel_size': self.conv_kernel_size,
            'pool_size': self.pool_size,
            'gru_units': self.gru_units,
            'dropout_rate': self.dropout_rate,
            'recurrent_dropout': self.recurrent_dropout,
            'dense_units': self.dense_units,
            'learning_rate': self.learning_rate,
            'total_parameters': self.model.count_params() if self.model else 0
        }


def create_cnn_gru_model(input_shape, n_classes, **kwargs):
    """Convenience function to create CNN-GRU model."""
    return CNNGRUModel(input_shape, n_classes, **kwargs)
