import pandas as pd
import glob

# Get latest results folder
latest = max(glob.glob('results/run_*'), key=lambda x: x)
df = pd.read_csv(f'{latest}/metrics_summary.csv', index_col=0)

print('\n' + '='*80)
print('MODEL PERFORMANCE COMPARISON')
print('='*80)
print(df[['test_accuracy', 'test_precision', 'test_recall', 'test_f1']].to_string())
print('\n' + '='*80)
print(f'Best Model: {df["test_accuracy"].idxmax().upper().replace("_", " ")}')
print(f'Best Accuracy: {df["test_accuracy"].max():.4f}')
print('='*80)
