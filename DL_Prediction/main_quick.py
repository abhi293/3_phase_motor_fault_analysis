"""
QUICK Deep Learning Pipeline - Optimized for Speed
==================================================
"""

import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow import keras
from tensorflow.keras import layers


def create_simple_tcn(input_shape, n_classes):
    """Simple TCN model."""
    inputs = keras.Input(shape=input_shape, name='input')
    
    x = layers.Conv1D(32, 3, padding='same', activation='relu')(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.Conv1D(64, 3, padding='same', dilation_rate=2, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def create_lstm_model(input_shape, n_classes):
    """Simple LSTM model."""
    inputs = keras.Input(shape=input_shape, name='input')
    
    x = layers.LSTM(64, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def create_gru_model(input_shape, n_classes):
    """Simple GRU model."""
    inputs = keras.Input(shape=input_shape, name='input')
    
    x = layers.GRU(64, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.GRU(32)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def create_cnn_gru_model(input_shape, n_classes):
    """CNN-GRU hybrid model."""
    inputs = keras.Input(shape=input_shape, name='input')
    
    x = layers.Conv1D(32, 3, padding='same', activation='relu')(inputs)
    x = layers.MaxPooling1D(2)(x)
    x = layers.GRU(64, return_sequences=True)(x)
    x = layers.GRU(32)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


print("\n" + "="*80)
print("QUICK DL FAULT PREDICTION PIPELINE")
print("="*80)

# Load data
df = pd.read_csv('../3_phase_different_faults_simulation.csv')
print(f"\n✓ Loaded {len(df):,} samples")

# Encode
le = LabelEncoder()
df['Fault_Encoded'] = le.fit_transform(df['Fault'])
class_names = le.classes_

print(f"✓ {len(class_names)} fault classes")

# Normalize
scaler = StandardScaler()
currents = scaler.fit_transform(df[['Ir', 'Iy', 'Ib']].values)

# Windows
W, H = 64, 10
X, y = [], []
for i in range(len(df) - W - H + 1):
    X.append(currents[i:i+W])
    y.append(df['Fault_Encoded'].iloc[i + W + H - 1])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)
print(f"✓ {len(X):,} windows created")

# Split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp)
print(f"✓ Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")

# Create output
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f'results_final/run_{timestamp}'
os.makedirs(output_dir, exist_ok=True)

# Train models
models_config = [
    ('TCN', create_simple_tcn),
    ('LSTM', create_lstm_model),
    ('GRU', create_gru_model),
    ('CNN-GRU', create_cnn_gru_model)
]

results = []

for name, model_fn in models_config:
    print(f"\n{'='*80}")
    print(f"TRAINING {name}")
    print(f"{'='*80}")
    
    model = model_fn((W, 3), len(class_names))
    
    callbacks = [
        keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-5)
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=128,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(y_test, y_pred, average=None, zero_division=0)
    
    print(f"\n{name} Results:")
    print(f"  Accuracy:  {acc*100:.2f}%")
    print(f"  Precision: {prec*100:.2f}%")
    print(f"  Recall:    {rec*100:.2f}%")
    print(f"  F1-Score:  {f1*100:.2f}%")
    
    results.append({
        'model': name,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'precision_per_class': prec_per,
        'recall_per_class': rec_per,
        'f1_per_class': f1_per,
        'confusion_matrix': cm
    })
    
    model.save(f'{output_dir}/{name.lower()}_model.keras')

# Save results
pd.DataFrame([{k: v for k, v in r.items() if k not in ['precision_per_class', 'recall_per_class', 'f1_per_class', 'confusion_matrix']} 
              for r in results]).to_csv(f'{output_dir}/results_summary.csv', index=False)

# Visualizations
print(f"\n{'='*80}")
print("CREATING VISUALIZATIONS")
print(f"{'='*80}")

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300

# 1. Model Comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
models = [r['model'] for r in results]
metrics = ['accuracy', 'precision', 'recall', 'f1']
metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c']

for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
    ax = axes[idx // 2, idx % 2]
    values = [r[metric] * 100 for r in results]
    bars = ax.bar(models, values, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
               f'**{val:.1f}%**', ha='center', va='bottom', fontweight='bold', fontsize=16)
    
    ax.set_ylabel(f'{name} (%)', fontweight='bold', fontsize=16)
    ax.set_ylim(0, 105)
    ax.set_title(f'**{name} Comparison**', fontweight='bold', fontsize=18)
    ax.grid(axis='y', alpha=0.3, linewidth=1.5)
    ax.tick_params(axis='both', labelsize=14, width=2)
    
    for label in ax.get_xticklabels():
        label.set_fontweight('bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/model_comparison.png', bbox_inches='tight', dpi=300)
print("[OK] model_comparison.png")
plt.close()

# 2. Confusion Matrices
fig, axes = plt.subplots(2, 2, figsize=(22, 20))

for idx, result in enumerate(results):
    ax = axes[idx // 2, idx % 2]
    cm = result['confusion_matrix']
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='RdYlGn', 
               xticklabels=class_names, yticklabels=class_names,
               ax=ax, cbar_kws={'label': 'Percentage (%)'}, 
               linewidths=3, linecolor='black',
               annot_kws={'fontsize': 13, 'fontweight': 'bold'},
               vmin=0, vmax=100)
    
    ax.set_title(f'**{result["model"]} - Accuracy: {result["accuracy"]*100:.2f}%**',
                fontweight='bold', fontsize=20, pad=20)
    ax.set_xlabel('**Predicted Class**', fontweight='bold', fontsize=16)
    ax.set_ylabel('**True Class**', fontweight='bold', fontsize=16)
    ax.tick_params(axis='both', labelsize=13, width=2)
    
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/confusion_matrices.png', bbox_inches='tight', dpi=300)
print("[OK] confusion_matrices.png")
plt.close()

# 3. Per-Class Performance
fig, ax = plt.subplots(figsize=(18, 9))

perf_data = []
for result in results:
    perf_data.append(result['f1_per_class'] * 100)

perf_df = pd.DataFrame(perf_data, index=[r['model'] for r in results], columns=class_names)

sns.heatmap(perf_df, annot=True, fmt='.1f', cmap='RdYlGn', 
           cbar_kws={'label': '**F1-Score (%)**'}, 
           linewidths=3, linecolor='black',
           annot_kws={'fontsize': 14, 'fontweight': 'bold'}, 
           vmin=0, vmax=100)

ax.set_title('**Per-Class F1-Score Heatmap**', fontweight='bold', fontsize=22, pad=20)
ax.set_xlabel('**Fault Class**', fontweight='bold', fontsize=16)
ax.set_ylabel('**Model**', fontweight='bold', fontsize=16)
ax.tick_params(axis='both', labelsize=14, width=2)

for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontweight('bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/perclass_performance.png', bbox_inches='tight', dpi=300)
print("[OK] perclass_performance.png")
plt.close()

# 4. Performance Table
fig, ax = plt.subplots(figsize=(16, 7))
ax.axis('off')

table_data = []
for result in results:
    table_data.append([
        f"**{result['model']}**",
        f"**{result['accuracy']*100:.2f}%**",
        f"**{result['precision']*100:.2f}%**",
        f"**{result['recall']*100:.2f}%**",
        f"**{result['f1']*100:.2f}%**"
    ])

table = ax.table(cellText=table_data,
                colLabels=['**Model**', '**Accuracy**', '**Precision**', '**Recall**', '**F1-Score**'],
                cellLoc='center',
                loc='center',
                colWidths=[0.15, 0.15, 0.15, 0.15, 0.15])

table.auto_set_font_size(False)
table.set_fontsize(16)
table.scale(1, 3.5)

for i in range(5):
    cell = table[(0, i)]
    cell.set_facecolor('#2c3e50')
    cell.set_text_props(weight='bold', color='white', fontsize=18)

colors = ['#ecf0f1', '#ffffff']
for i in range(1, len(table_data) + 1):
    for j in range(5):
        cell = table[(i, j)]
        cell.set_facecolor(colors[i % 2])
        cell.set_text_props(weight='bold', fontsize=16)

ax.set_title('**Model Performance Summary**', fontweight='bold', fontsize=24, pad=25)

plt.tight_layout()
plt.savefig(f'{output_dir}/performance_table.png', bbox_inches='tight', dpi=300)
print("[OK] performance_table.png")
plt.close()

# Final Summary
print(f"\n{'='*80}")
print("**FINAL RESULTS**")
print(f"{'='*80}\n")

for result in results:
    print(f"**{result['model']:10s}**: Accuracy = **{result['accuracy']*100:.2f}%**, F1 = **{result['f1']*100:.2f}%**")

best_model = max(results, key=lambda x: x['accuracy'])
print(f"\n**✓ Best Model: {best_model['model']} with {best_model['accuracy']*100:.2f}% accuracy**")
print(f"\n**✓ Results saved to: {output_dir}/**")
print("="*80 + "\n")
