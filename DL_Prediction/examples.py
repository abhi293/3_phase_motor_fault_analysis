"""
Example Usage Scenarios for Future Fault Prediction Pipeline

This file demonstrates various use cases and parameter combinations.
"""

print("="*80)
print("FUTURE FAULT CLASS PREDICTION - USAGE EXAMPLES")
print("="*80)
print()

examples = []

# Example 1: Quick test with TCN
examples.append({
    'name': 'Quick TCN Test',
    'description': 'Fast training for initial testing',
    'command': 'python main.py --models tcn --window 32 --horizon 5 --epochs 20 --batch_size 64',
    'use_case': 'Initial testing, quick results',
    'expected_time': '~5-10 minutes'
})

# Example 2: Full TCN training (publication quality)
examples.append({
    'name': 'Publication-Ready TCN',
    'description': 'Comprehensive TCN training with optimal parameters',
    'command': 'python main.py --models tcn --window 64 --horizon 10 --epochs 100 --batch_size 32 --tcn_blocks 4 --tcn_filters 64',
    'use_case': 'Main model for paper, best performance',
    'expected_time': '~30-60 minutes'
})

# Example 3: Compare all models
examples.append({
    'name': 'Compare All Models',
    'description': 'Train and compare TCN, LSTM, GRU, CNN-GRU',
    'command': 'python main.py --models all --window 64 --horizon 10 --epochs 50 --batch_size 32',
    'use_case': 'Comprehensive comparison for paper',
    'expected_time': '~2-3 hours'
})

# Example 4: Baseline LSTM
examples.append({
    'name': 'LSTM Baseline',
    'description': 'Standard LSTM model for comparison',
    'command': 'python main.py --models lstm --window 64 --horizon 10 --lstm_units 128 64 --epochs 50',
    'use_case': 'Baseline temporal predictor',
    'expected_time': '~20-30 minutes'
})

# Example 5: Fast GRU
examples.append({
    'name': 'Fast GRU Model',
    'description': 'Quicker alternative to LSTM',
    'command': 'python main.py --models gru --window 64 --horizon 10 --gru_units 128 64 --epochs 50',
    'use_case': 'Faster training, good performance',
    'expected_time': '~15-25 minutes'
})

# Example 6: Horizon analysis
examples.append({
    'name': 'Prediction Horizon Analysis',
    'description': 'Compare performance at Δ=5, 10, 20 steps',
    'command': 'python main.py --models tcn --horizon_analysis --horizon_model tcn --epochs 50',
    'use_case': 'Show how early faults can be predicted',
    'expected_time': '~1-2 hours (trains 3 models)'
})

# Example 7: Short-term prediction
examples.append({
    'name': 'Short-Term Prediction',
    'description': 'Predict very near future (5 steps ahead)',
    'command': 'python main.py --models tcn --window 32 --horizon 5 --epochs 50',
    'use_case': 'Immediate fault warning system',
    'expected_time': '~15-20 minutes'
})

# Example 8: Long-term prediction
examples.append({
    'name': 'Long-Term Prediction',
    'description': 'Predict further ahead (20 steps)',
    'command': 'python main.py --models tcn --window 128 --horizon 20 --epochs 100',
    'use_case': 'Early warning for maintenance planning',
    'expected_time': '~45-60 minutes'
})

# Example 9: CNN-GRU for subtle patterns
examples.append({
    'name': 'CNN-GRU Hybrid',
    'description': 'Extract local patterns + temporal dynamics',
    'command': 'python main.py --models cnn_gru --window 64 --horizon 10 --conv_filters 64 128 --epochs 50',
    'use_case': 'When fault precursors are subtle',
    'expected_time': '~30-40 minutes'
})

# Example 10: Custom TCN architecture
examples.append({
    'name': 'Deep TCN (More Blocks)',
    'description': 'Larger receptive field with more TCN blocks',
    'command': 'python main.py --models tcn --tcn_blocks 6 --tcn_filters 128 --window 64 --epochs 100',
    'use_case': 'Complex temporal patterns, more parameters',
    'expected_time': '~45-60 minutes'
})

# Example 11: Minimal resource usage
examples.append({
    'name': 'Minimal Resource Usage',
    'description': 'Small model for constrained environments',
    'command': 'python main.py --models tcn --tcn_blocks 2 --tcn_filters 32 --window 32 --batch_size 16 --epochs 30',
    'use_case': 'Limited GPU/CPU memory',
    'expected_time': '~5-10 minutes'
})

# Example 12: Custom data path
examples.append({
    'name': 'Custom Data Path',
    'description': 'Use data from different location',
    'command': 'python main.py --data /path/to/your/data.csv --models tcn --window 64 --horizon 10',
    'use_case': 'Using different dataset',
    'expected_time': 'Depends on data size'
})

# Print all examples
for i, example in enumerate(examples, 1):
    print(f"\n{'='*80}")
    print(f"Example {i}: {example['name']}")
    print(f"{'='*80}")
    print(f"Description: {example['description']}")
    print(f"Use Case: {example['use_case']}")
    print(f"Expected Time: {example['expected_time']}")
    print(f"\nCommand:")
    print(f"  {example['command']}")
    print()

print("="*80)
print("PARAMETER GUIDELINES")
print("="*80)
print("""
Window Length (W):
  - 32: Fast training, less context
  - 64: Balanced (recommended)
  - 128: More context, slower training

Prediction Horizon (Δ):
  - 5: Short-term, easier prediction, higher accuracy
  - 10: Medium-term (recommended)
  - 20: Long-term, harder prediction, lower accuracy

Model Selection:
  - TCN: Best overall, publication headline model
  - LSTM: Standard baseline, well-established
  - GRU: Faster than LSTM, comparable performance
  - CNN-GRU: Good for subtle patterns

Batch Size:
  - 16: Low memory, slower training
  - 32: Balanced (recommended)
  - 64: Faster training, needs more memory

Epochs:
  - 30: Quick testing
  - 50: Balanced (recommended)
  - 100: Publication quality

Data Split:
  - Time-based: Last 15% = Test, Previous 15% = Val
  - NO random shuffling (prevents data leakage)

Outputs:
  - Individual confusion matrices per model
  - Individual classification reports per model
  - Metric comparison bar charts (accuracy, precision, recall, F1)
  - Training history curves
  - CSV results summary
  - Saved models (.keras format)
""")

print("="*80)
print("WORKFLOW RECOMMENDATIONS")
print("="*80)
print("""
Step 1: Quick Test
  → Run Example 1 to verify everything works

Step 2: Model Selection
  → Run Example 3 to compare all models
  → Identify best performer

Step 3: Deep Dive
  → Run Example 2 with best model for publication

Step 4: Horizon Analysis
  → Run Example 6 to show prognostic capability

Step 5: Customize
  → Adjust parameters based on your specific needs
  → Try different window lengths, horizons, architectures
""")

print("="*80)
print("For more details, see README.md")
print("="*80)
print()
