# Future Fault Class Prediction using Deep Learning

This project implements temporal deep learning models for predicting induction motor fault classes **Δ steps ahead** using past three-phase current signals.

## 🔮 Problem Formulation

**Prediction vs Classification:**
- **Classification** (previous work in `ML/`): Given currents at time *t*, identify fault at time *t*
- **Prediction** (this work): Given currents up to time *t*, predict fault at time *t + Δ*

This is **prognostic** rather than diagnostic.

## 🏗️ Architecture Overview

### Data Preparation Pipeline
1. **Sliding Windows**: Extract sequences of W past samples (e.g., 64 samples)
2. **Time-Shifted Labels**: Label each window with the fault class Δ steps in the future
3. **Time-Based Split**: Train/Val/Test split by time (not random) to prevent data leakage

### Models Implemented

#### 1. **TCN (Temporal Convolutional Network)** ⭐ PRIMARY MODEL
- Dilated causal convolutions for long-range dependencies
- No recurrence → stable and fast training
- Often outperforms LSTM in time series prediction
- **Recommended as headline model for publications**

#### 2. **LSTM (Long Short-Term Memory)**
- Baseline recurrent predictor
- Standard approach in temporal prediction literature
- Comparison benchmark

#### 3. **GRU (Gated Recurrent Unit)**
- Faster alternative to LSTM
- Fewer parameters, comparable performance
- Good for quicker experiments

#### 4. **CNN-GRU Hybrid**
- CNN for local pattern extraction
- GRU for temporal modeling
- Useful when fault precursors are subtle

## 📊 Key Outputs

All outputs match the ML classification work structure:
- **Individual confusion matrices** per model
- **Individual classification reports** per model
- **Metric comparison bar charts** (accuracy, precision, recall, F1)
- **Training history curves** (loss, accuracy)
- **Prediction horizon analysis** (performance vs Δ)
- **CSV results summary**

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Basic Usage

Train TCN model with default parameters:
```bash
python main.py --data ../3_phase_different_faults_simulation.csv --models tcn
```

Train multiple models:
```bash
python main.py --models tcn lstm gru --window 64 --horizon 10 --epochs 50
```

Train all models:
```bash
python main.py --models all --epochs 100 --batch_size 64
```

### Prediction Horizon Analysis

Compare performance across different prediction horizons (Δ = 5, 10, 20):
```bash
python main.py --models tcn --horizon_analysis --horizon_model tcn
```

## 📋 Command-Line Arguments

### Data Parameters
- `--data`: Path to CSV file (default: `../3_phase_different_faults_simulation.csv`)
- `--window`: Window length W - past samples to use (default: 64)
- `--horizon`: Prediction horizon Δ - steps ahead to predict (default: 10)
- `--stride`: Step between consecutive windows (default: 1)
- `--test_size`: Test set fraction, last X% by time (default: 0.15)
- `--val_size`: Validation set fraction (default: 0.15)
- `--reset_at_fault`: Reset windowing at fault transitions (default: True)

### Model Selection
- `--models`: Models to train: `tcn`, `lstm`, `gru`, `cnn_gru`, or `all`

### Training Parameters
- `--epochs`: Maximum training epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--learning_rate`: Learning rate (default: 0.001)
- `--early_stopping`: Early stopping patience in epochs (default: 10)
- `--dropout`: Dropout rate (default: 0.3)

### Model-Specific Parameters

**TCN:**
- `--tcn_blocks`: Number of TCN blocks (default: 4)
- `--tcn_filters`: Filters per block (default: 64)
- `--tcn_kernel`: Kernel size (default: 3)

**LSTM/GRU:**
- `--lstm_units`: LSTM layer sizes (default: 128 64)
- `--gru_units`: GRU layer sizes (default: 128 64)
- `--recurrent_dropout`: Recurrent dropout (default: 0.2)

**CNN-GRU:**
- `--conv_filters`: CNN filter counts (default: 64 128)
- `--conv_kernel`: CNN kernel size (default: 3)
- `--pool_size`: Pooling size (default: 2)

### Output Parameters
- `--output_dir`: Output directory (default: `results`)
- `--save_models`: Save trained models (default: True)
- `--verbose`: Training verbosity 0/1/2 (default: 1)

### Horizon Analysis
- `--horizon_analysis`: Run horizon analysis (Δ=5,10,20)
- `--horizon_model`: Model for analysis: `tcn`, `lstm`, `gru`, `cnn_gru`

## 📈 Example Workflows

### 1. Quick Experiment (Fast Training)
```bash
python main.py --models tcn --epochs 30 --batch_size 64 --window 32
```

### 2. Full Comparison (All Models)
```bash
python main.py --models all --epochs 100 --batch_size 32 --save_models
```

### 3. Publication-Ready TCN
```bash
python main.py --models tcn --window 64 --horizon 10 \
               --tcn_blocks 4 --tcn_filters 64 \
               --epochs 100 --batch_size 32 \
               --early_stopping 15
```

### 4. Horizon Analysis
```bash
python main.py --models tcn --horizon_analysis --horizon_model tcn --epochs 50
```

### 5. Different Window Lengths
```bash
# Short window (faster, less context)
python main.py --models tcn --window 32 --horizon 5

# Long window (slower, more context)
python main.py --models tcn --window 128 --horizon 20
```

## 📁 Project Structure

```
DL_Prediction/
├── main.py                    # Main execution script
├── models/
│   ├── __init__.py
│   ├── tcn_model.py          # TCN implementation
│   ├── lstm_model.py         # LSTM implementation
│   ├── gru_model.py          # GRU implementation
│   └── cnn_gru_model.py      # CNN-GRU hybrid
├── utils/
│   ├── __init__.py
│   ├── data_loader.py        # Windowing & time-shifted labeling
│   ├── evaluator.py          # Metrics computation
│   └── visualizer.py         # Plot generation
├── results/                   # Output directory
│   └── run_YYYYMMDD_HHMMSS/  # Timestamped run folders
│       ├── config.txt         # Run configuration
│       ├── *.png              # Visualizations
│       ├── *.csv              # Results summary
│       └── *.keras            # Saved models
├── README.md
└── requirements.txt
```

## 🔬 Scientific Contributions

This implementation provides:

1. **Clean Problem Formulation**: True temporal prediction (not just classification)
2. **No Data Leakage**: Time-based splits, causal windowing
3. **Comprehensive Evaluation**: Horizon analysis shows "how early" faults can be predicted
4. **Industry Relevance**: Proactive fault detection enables preventive maintenance
5. **Publication-Ready**: TCN as novel approach vs standard LSTM baseline

## 📊 Expected Results

Typical performance:
- **TCN**: Highest accuracy, especially for longer horizons
- **LSTM/GRU**: Competitive baseline, slightly lower than TCN
- **CNN-GRU**: Good when local distortions matter
- **Horizon Effect**: Accuracy decreases as Δ increases (expected behavior)

## 📝 Citation Format

When using this work, consider citing:

```
Future Fault Class Prediction in Three-Phase Induction Motors using 
Temporal Convolutional Networks
- Input: Past W samples of three-phase currents
- Output: Fault class Δ steps in the future
- Models: TCN (primary), LSTM/GRU (baselines), CNN-GRU (hybrid)
- Key Result: Prognostic capability demonstrated via horizon analysis
```

## 🔗 Relation to ML Classification Work

- **ML folder** (`../ML/`): Contains traditional ML models for current fault classification
- **DL_Prediction folder** (this): Deep learning models for future fault prediction
- **Same visualizations**: Both maintain identical output structure (graphs, plots, matrices, CSV)
- **Different tasks**: Classification (diagnose now) vs Prediction (forecast future)

## 🛠️ Troubleshooting

**Out of memory:**
- Reduce `--batch_size` (try 16 or 8)
- Reduce `--window` (try 32 instead of 64)
- Use fewer models

**Training too slow:**
- Reduce `--epochs`
- Increase `--batch_size`
- Use `--stride 2` or higher
- Try GRU instead of LSTM

**Poor performance:**
- Increase `--window` (more context)
- Decrease `--horizon` (easier prediction)
- Increase `--epochs`
- Try TCN model

## 📞 Support

For issues, questions, or contributions, please refer to the project documentation or contact the development team.

---

**Project Status**: Production-ready
**Last Updated**: January 2026
**Python Version**: 3.8+
**TensorFlow Version**: 2.10+
