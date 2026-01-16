"""
Temporal Convolutional Network (TCN) for Future Fault Prediction

TCN is the PRIMARY MODEL for this work because:
  1. Captures long-term dependencies via dilated convolutions
  2. No recurrence → stable and fast training
  3. Parallel processing of sequences
  4. Often outperforms LSTM in time series prediction tasks

Architecture:
  Input (W, 3) → TCN Blocks → Global Pooling → Dense → Softmax (n_classes)
  
Each TCN block:
  - Dilated causal convolutions
  - Residual connections
  - Layer normalization
  - Dropout for regularization
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import os
import json
import warnings
warnings.filterwarnings('ignore')


class TCNBlock(layers.Layer):
    """
    Single TCN residual block with dilated causal convolutions.
    
    Key features:
      - Dilation increases receptive field exponentially
      - Causal padding ensures no future information leakage
      - Residual connection for gradient flow
    """
    
    def __init__(self, filters, kernel_size, dilation_rate, dropout_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.dropout_rate = dropout_rate
        
        # Causal convolution 1
        self.conv1 = layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding='causal',
            activation='relu'
        )
        self.norm1 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout_rate)
        
        # Causal convolution 2
        self.conv2 = layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding='causal',
            activation='relu'
        )
        self.norm2 = layers.LayerNormalization()
        self.dropout2 = layers.Dropout(dropout_rate)
        
        # Residual connection (match dimensions if needed)
        self.downsample = None
    
    def build(self, input_shape):
        # Add 1x1 conv if input channels != output filters
        if input_shape[-1] != self.filters:
            self.downsample = layers.Conv1D(filters=self.filters, kernel_size=1, padding='same')
        super().build(input_shape)
    
    def call(self, inputs, training=False):
        # First conv block
        x = self.conv1(inputs)
        x = self.norm1(x, training=training)
        x = self.dropout1(x, training=training)
        
        # Second conv block
        x = self.conv2(x)
        x = self.norm2(x, training=training)
        x = self.dropout2(x, training=training)
        
        # Residual connection
        if self.downsample is not None:
            residual = self.downsample(inputs)
        else:
            residual = inputs
        
        return layers.Activation('relu')(x + residual)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'dilation_rate': self.dilation_rate,
            'dropout_rate': self.dropout_rate
        })
        return config


class TCNModel:
    """
    Temporal Convolutional Network for future fault class prediction.
    
    ⭐ This should be the HEADLINE MODEL in your paper.
    
    Architecture:
      - Multiple TCN blocks with increasing dilation
      - Global pooling to aggregate temporal features
      - Dense classification head
    """
    
    def __init__(self,
                 input_shape,
                 n_classes,
                 num_blocks=4,
                 filters=64,
                 kernel_size=3,
                 dropout_rate=0.2,
                 dense_units=128,
                 learning_rate=0.001):
        """
        Initialize TCN model.
        
        Args:
            input_shape: (window_length, n_features) e.g., (64, 3)
            n_classes: number of fault classes
            num_blocks: number of TCN blocks (more = larger receptive field)
            filters: number of filters per conv layer
            kernel_size: size of convolutional kernel
            dropout_rate: dropout probability
            dense_units: units in dense layer before output
            learning_rate: optimizer learning rate
        """
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.num_blocks = num_blocks
        self.filters = filters
        self.kernel_size = kernel_size
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units
        self.learning_rate = learning_rate
        
        self.model = None
        self.history = None
        
        # Build model
        self._build_model()
    
    def _build_model(self):
        """Construct TCN architecture."""
        # Input layer
        inputs = layers.Input(shape=self.input_shape, name='input_sequence')
        
        # Stack of TCN blocks with exponentially increasing dilation
        x = inputs
        for i in range(self.num_blocks):
            dilation_rate = 2 ** i  # 1, 2, 4, 8, ...
            x = TCNBlock(
                filters=self.filters,
                kernel_size=self.kernel_size,
                dilation_rate=dilation_rate,
                dropout_rate=self.dropout_rate,
                name=f'tcn_block_{i+1}'
            )(x)
        
        # Global pooling to aggregate temporal features
        x = layers.GlobalAveragePooling1D(name='global_pooling')(x)
        
        # Dense layers for classification
        x = layers.Dense(self.dense_units, activation='relu', name='dense_1')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout_final')(x)
        
        # Output layer
        outputs = layers.Dense(self.n_classes, activation='softmax', name='output')(x)
        
        # Create model
        self.model = Model(inputs=inputs, outputs=outputs, name='TCN_FaultPredictor')
        
        # Use standard cross-entropy (PROVEN TO WORK)
        loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=False)
        
        # Compile
        self.model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=self.learning_rate,
                clipnorm=1.0  # Gradient clipping for stability
            ),
            loss=loss_fn,
            metrics=['accuracy']
        )
        
        print(f"\n{'='*80}")
        print("TCN MODEL ARCHITECTURE")
        print(f"{'='*80}")
        self.model.summary()
        print(f"{'='*80}\n")
    
    def train(self, X_train, y_train, X_val, y_val, 
              epochs=50, batch_size=32, verbose=1,
              early_stopping_patience=10,
              reduce_lr_patience=5, class_weight=None):
        """
        Train TCN model with validation monitoring.
        
        Args:
            X_train: training sequences (N, W, 3)
            y_train: training labels (N,)
            X_val: validation sequences
            y_val: validation labels
            epochs: maximum training epochs
            batch_size: batch size
            verbose: verbosity level (0, 1, or 2)
            early_stopping_patience: epochs to wait before early stopping
            reduce_lr_patience: epochs to wait before reducing learning rate
            class_weight: dictionary mapping class indices to weights
            
        Returns:
            Training history dictionary
        """
        print(f"\n{'='*80}")
        print("TRAINING TCN MODEL")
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
                min_lr=1e-5,  # FIXED: was 1e-6, causing LR to drop too low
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
        """
        Make predictions.
        
        Args:
            X: input sequences (N, W, 3)
            
        Returns:
            Predicted class probabilities (N, n_classes)
        """
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X, y, verbose=0):
        """
        Evaluate model.
        
        Args:
            X: input sequences
            y: true labels
            verbose: verbosity level
            
        Returns:
            [loss, accuracy]
        """
        return self.model.evaluate(X, y, verbose=verbose)
    
    def save(self, filepath):
        """
        Save model to file.
        
        Args:
            filepath: path to save model (without extension)
        """
        # Save Keras model
        model_path = f"{filepath}.keras"
        self.model.save(model_path)
        
        # Save config
        config = {
            'input_shape': self.input_shape,
            'n_classes': self.n_classes,
            'num_blocks': self.num_blocks,
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'dropout_rate': self.dropout_rate,
            'dense_units': self.dense_units,
            'learning_rate': self.learning_rate
        }
        config_path = f"{filepath}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
        
        # Save history if available
        if self.history is not None:
            history_path = f"{filepath}_history.json"
            with open(history_path, 'w') as f:
                # Convert numpy arrays to lists for JSON serialization
                history_json = {k: [float(v) for v in vals] for k, vals in self.history.items()}
                json.dump(history_json, f, indent=4)
        
        print(f"   ✓ Saved TCN model: {model_path}")
        print(f"   ✓ Saved config: {config_path}")
        if self.history:
            print(f"   ✓ Saved history: {history_path}")
    
    @classmethod
    def load(cls, filepath):
        """
        Load model from file.
        
        Args:
            filepath: path to saved model (without extension)
            
        Returns:
            Loaded TCNModel instance
        """
        # Load config
        config_path = f"{filepath}_config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Create instance
        instance = cls(**config)
        
        # Load Keras model
        model_path = f"{filepath}.keras"
        instance.model = keras.models.load_model(
            model_path,
            custom_objects={'TCNBlock': TCNBlock}
        )
        
        # Load history if available
        history_path = f"{filepath}_history.json"
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                instance.history = json.load(f)
        
        print(f"   ✓ Loaded TCN model from {model_path}")
        return instance
    
    def get_config(self):
        """Return model configuration."""
        return {
            'model_name': 'TCN',
            'input_shape': self.input_shape,
            'n_classes': self.n_classes,
            'num_blocks': self.num_blocks,
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'dropout_rate': self.dropout_rate,
            'dense_units': self.dense_units,
            'learning_rate': self.learning_rate,
            'total_parameters': self.model.count_params() if self.model else 0
        }


def create_tcn_model(input_shape, n_classes, **kwargs):
    """
    Convenience function to create TCN model.
    
    Args:
        input_shape: (window_length, n_features)
        n_classes: number of fault classes
        **kwargs: additional parameters for TCNModel
        
    Returns:
        TCNModel instance
    """
    return TCNModel(input_shape, n_classes, **kwargs)
