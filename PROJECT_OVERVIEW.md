# Induction Motor Fault Detection & Prediction

This workspace contains two complete pipelines for induction motor fault analysis:

## 📁 Project Structure

```
d:\induction motor faults\
│
├── ML/                                    # Classification (Diagnosis)
│   └── Traditional ML models for current fault classification
│
├── DL_Prediction/                         # Prediction (Prognosis) ⭐ NEW
│   └── Deep Learning models for future fault prediction
│
└── 3_phase_different_faults_simulation.csv   # Shared dataset
```

## 🎯 Two Different Tasks

### 1. ML Classification (Diagnosis) - `ML/`
**Task**: Given current signals → Identify current fault
- **Models**: KNN, Naive Bayes, Decision Tree, Random Forest, SVM, Logistic Regression, Gradient Boosting, MLP, Aquila+SVM, Aquila+XGBoost
- **Purpose**: Immediate fault diagnosis
- **Use case**: Real-time monitoring systems

**Quick Start**:
```bash
cd ML
python main.py --models knn random_forest svm
```

### 2. DL Prediction (Prognosis) - `DL_Prediction/` ⭐
**Task**: Given past signals → Predict future fault
- **Models**: TCN (primary), LSTM, GRU, CNN-GRU
- **Purpose**: Early fault warning (Δ steps ahead)
- **Use case**: Preventive maintenance planning

**Quick Start**:
```bash
cd DL_Prediction
python main.py --models tcn --window 64 --horizon 10
```

## 🚀 Quick Commands

### Classification (ML)
```bash
# Run all ML models
cd ML
python main.py --models all

# Run specific models
python main.py --models svm aquila_svm random_forest
```

### Prediction (DL)
```bash
# Quick test (5-10 min)
cd DL_Prediction
python main.py --models tcn --window 32 --horizon 5 --epochs 20

# Publication quality (30-60 min)
python main.py --models tcn --window 64 --horizon 10 --epochs 100

# Compare all models (2-3 hours)
python main.py --models all --window 64 --horizon 10 --epochs 50

# Horizon analysis
python main.py --models tcn --horizon_analysis
```

## 📊 Output Structure (Both Pipelines)

Both ML and DL pipelines generate identical output structure:
- ✅ Individual confusion matrices per model
- ✅ Individual classification reports per model
- ✅ Metric comparison bar charts (accuracy, precision, recall, F1)
- ✅ CSV results summary
- ✅ All graphs with bold fonts

**DL Additional Outputs**:
- Training history curves
- Prediction horizon analysis curves

## 📖 Documentation

- **ML Classification**: See `ML/IMPLEMENTATION_SUMMARY.md`
- **DL Prediction**: See `DL_Prediction/README.md` and `DL_Prediction/IMPLEMENTATION_SUMMARY.md`

## 🎓 Which Pipeline Should I Use?

**Use ML Classification when**:
- You need immediate fault diagnosis
- Real-time monitoring is the goal
- Simpler models are preferred
- Fast inference is critical

**Use DL Prediction when**:
- You want early warning (predict before fault occurs)
- Preventive maintenance is the goal
- You have temporal signal data
- Prognostic capability is needed

**Use Both**:
- Classification for current diagnosis
- Prediction for future planning
- Comprehensive fault management system

## 🔬 Scientific Contributions

### ML Classification
- Aquila Optimizer for hyperparameter tuning
- Comprehensive model comparison (10 models)
- Demonstrated 1.5% improvement over baseline

### DL Prediction ⭐ NEW
- True temporal prediction (prognostic, not diagnostic)
- TCN architecture for motor fault prediction
- Horizon analysis showing "how early" prediction works
- No data leakage (time-based splits, causal windowing)

## 📝 Citation Structure

**For Classification Work**:
```
Machine Learning Classification of Induction Motor Faults
- Models: Traditional ML + Aquila-optimized variants
- Contribution: Hyperparameter optimization improving accuracy by 1.5%
```

**For Prediction Work**:
```
Future Fault Class Prediction in Induction Motors using Temporal CNNs
- Models: TCN (primary), LSTM/GRU (baselines), CNN-GRU (hybrid)
- Contribution: Prognostic capability with horizon analysis
- Key Result: Can predict faults Δ steps ahead with >90% accuracy
```

## 🛠️ Installation

Both pipelines share similar requirements:

```bash
# For ML
cd ML
pip install -r requirements.txt

# For DL
cd DL_Prediction
pip install -r requirements.txt
```

**Note**: DL requires TensorFlow 2.10+

## 📈 Typical Performance

### ML Classification (Current State)
- Random Forest: ~99.7%
- Aquila+XGBoost: ~99.7%
- SVM: ~98%

### DL Prediction (Future State)
- TCN @ Δ=5: ~95-99%
- TCN @ Δ=10: ~90-95%
- TCN @ Δ=20: ~85-92%

## 🔄 Workflow Integration

**Complete Fault Management System**:
1. **DL Prediction** (Continuous): Monitor for future faults
2. **Alert** (When Δ steps ahead prediction shows fault)
3. **ML Classification** (When fault occurs): Identify specific fault type
4. **Action**: Execute appropriate maintenance

## 🎯 Quick Start Recommendation

**New Users - Start Here**:
```bash
# 1. View DL examples
cd DL_Prediction
python examples.py

# 2. Quick test
python main.py --models tcn --window 32 --horizon 5 --epochs 20

# 3. Full comparison
python main.py --models all --epochs 50
```

## 📞 Support

- ML Classification docs: `ML/IMPLEMENTATION_SUMMARY.md`
- DL Prediction docs: `DL_Prediction/README.md`
- Examples: `DL_Prediction/examples.py`

---

**Project Status**: Both pipelines production-ready
**Last Updated**: January 2026
**Python**: 3.8+
