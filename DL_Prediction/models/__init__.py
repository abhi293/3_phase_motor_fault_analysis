"""Deep Learning models for future fault prediction."""
from .tcn_model import TCNModel, TCNBlock, create_tcn_model
from .lstm_model import LSTMModel, create_lstm_model
from .gru_model import GRUModel, create_gru_model
from .cnn_gru_model import CNNGRUModel, create_cnn_gru_model

__all__ = [
    'TCNModel',
    'TCNBlock',
    'create_tcn_model',
    'LSTMModel',
    'create_lstm_model',
    'GRUModel',
    'create_gru_model',
    'CNNGRUModel',
    'create_cnn_gru_model'
]
