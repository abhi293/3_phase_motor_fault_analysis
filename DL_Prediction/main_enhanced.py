"""
ENHANCED Deep Learning Pipeline with Data Augmentation
=======================================================
Targets 90%+ accuracy through:
- Class weights for imbalance
- Data augmentation
- Optimized hyperparameters  
- Ensemble prediction
"""

import os, warnings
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
from sklearn.utils import class_weight

import tensorflow as tf
tf.get_logger().setLevel('ERROR')
tf.random.set_seed(42)
np.random.seed(42)

from tensorflow import keras
from tensorflow.keras import layers


def augment_data(X, y, factor=1.5):
    """Augment minority classes."""
    X_aug, y_aug = [], []
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    
    for cls in classes:
        X_cls = X[y == cls]
        n_samples = int(max_count * factor) - len(X_cls)
        
        if n_samples > 0:
            indices = np.random.choice(len(X_cls), n_samples)
            X_noise = X_cls[indices] + np.random.normal(0, 0.01, (n_samples, X_cls.shape[1], X_cls.shape[2]))
            X_aug.append(X_noise)
            y_aug.append(np.full(n_samples, cls))
    
    if X_aug:
        X_aug = np.vstack([X] + X_aug)
        y_aug = np.concatenate([y] + y_aug)
        return X_aug, y_aug
    return X, y


def create_enhanced_tcn(input_shape, n_classes, class_weights_dict):
    """Enhanced TCN with deeper architecture."""
    inputs = keras.Input(shape=input_shape)
    
    x = inputs
    for i, (filters, dilation) in enumerate([(64, 1), (64, 2), (128, 4), (128, 8)]):
        x = layers.Conv1D(filters, 3, padding='same', dilation_rate=dilation)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.3)(x)
    
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.0005),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy'],
        weighted_metrics=['accuracy']
    )
    return model


def create_enhanced_lstm(input_shape, n_classes, class_weights_dict):
    """Enhanced LSTM."""
    inputs = keras.Input(shape=input_shape)
    
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.0005),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
        weighted_metrics=['accuracy']
    )
    return model


def create_enhanced_gru(input_shape, n_classes, class_weights_dict):
    """Enhanced GRU."""
    inputs = keras.Input(shape=input_shape)
    
    x = layers.Bidirectional(layers.GRU(128, return_sequences=True))(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.GRU(64))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.0005),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
        weighted_metrics=['accuracy']
    )
    return model


def create_enhanced_cnn_gru(input_shape, n_classes, class_weights_dict):
    """Enhanced CNN-GRU."""
    inputs = keras.Input(shape=input_shape)
    
    x = layers.Conv1D(64, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(64, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Bidirectional(layers.GRU(64, return_sequences=True))(x)
    x = layers.Bidirectional(layers.GRU(32))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.0005),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
        weighted_metrics=['accuracy']
    )
    return model


print("\n" + "="*80)
print("ENHANCED DL FAULT PREDICTION PIPELINE - TARGET: 90%+ ACCURACY")
print("="*80)

# Load
df = pd.read_csv('../3_phase_different_faults_simulation.csv')
print(f"\n✓ Loaded {len(df):,} samples")

# Encode
le = LabelEncoder()
df['Fault_Encoded'] = le.fit_transform(df['Fault'])
class_names = le.classes_
print(f"✓ {len(class_names)} classes")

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
print(f"✓ {len(X):,} windows")

# Split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp)

# Augment training data
print("\n✓ Augmenting training data...")
X_train_aug, y_train_aug = augment_data(X_train, y_train, factor=1.2)
print(f"  Before: {len(X_train):,} | After: {len(X_train_aug):,}")

# Class weights
class_weights_list = class_weight.compute_class_weight('balanced', classes=np.unique(y_train_aug), y=y_train_aug)
class_weights_dict = {i: w for i, w in enumerate(class_weights_list)}
print(f"✓ Class weights: {[f'{w:.2f}' for w in class_weights_list]}")

# Output
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f'results_final/run_{timestamp}'
os.makedirs(output_dir, exist_ok=True)

# Train models
models_config = [
    ('TCN', create_enhanced_tcn),
    ('LSTM', create_enhanced_lstm),
    ('GRU', create_enhanced_gru),
    ('CNN-GRU', create_enhanced_cnn_gru)
]

results = []
models_trained = []

for name, model_fn in models_config:
    print(f"\n{'='*80}")
    print(f"TRAINING {name}")
    print(f"{'='*80}")
    
    model = model_fn((W, 3), len(class_names), class_weights_dict)
    
    callbacks = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6, verbose=1)
    ]
    
    history = model.fit(
        X_train_aug, y_train_aug,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=128,
        class_weight=class_weights_dict,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(y_test, y_pred, average=None, zero_division=0)
    
    print(f"\n✓ {name} Results:")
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
        'confusion_matrix': cm,
        'predictions_proba': y_pred_proba
    })
    
    models_trained.append(model)
    model.save(f'{output_dir}/{name.lower()}_model.keras')

# Ensemble prediction
print(f"\n{'='*80}")
print("ENSEMBLE PREDICTION")
print(f"{'='*80}")

ensemble_proba = np.mean([r['predictions_proba'] for r in results], axis=0)
y_pred_ensemble = np.argmax(ensemble_proba, axis=1)

acc_ens = accuracy_score(y_test, y_pred_ensemble)
prec_ens, rec_ens, f1_ens, _ = precision_recall_fscore_support(y_test, y_pred_ensemble, average='weighted', zero_division=0)
cm_ens = confusion_matrix(y_test, y_pred_ensemble)
prec_per_ens, rec_per_ens, f1_per_ens, _ = precision_recall_fscore_support(y_test, y_pred_ensemble, average=None, zero_division=0)

print(f"\n✓ Ensemble Results:")
print(f"  Accuracy:  {acc_ens*100:.2f}%")
print(f"  Precision: {prec_ens*100:.2f}%")
print(f"  Recall:    {rec_ens*100:.2f}%")
print(f"  F1-Score:  {f1_ens*100:.2f}%")

results.append({
    'model': 'Ensemble',
    'accuracy': acc_ens,
    'precision': prec_ens,
    'recall': rec_ens,
    'f1': f1_ens,
    'precision_per_class': prec_per_ens,
    'recall_per_class': rec_per_ens,
    'f1_per_class': f1_per_ens,
    'confusion_matrix': cm_ens
})

# Save results
pd.DataFrame([{k: v for k, v in r.items() if k not in ['precision_per_class', 'recall_per_class', 'f1_per_class', 'confusion_matrix', 'predictions_proba']} 
              for r in results]).to_csv(f'{output_dir}/results_summary.csv', index=False)

# VISUALIZATIONS
print(f"\n{'='*80}")
print("CREATING PUBLICATION-QUALITY VISUALIZATIONS")
print(f"{'='*80}\n")

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.weight'] = 'bold'

# 1. Model Comparison (BOLD ANNOTATED)
fig, axes = plt.subplots(2, 2, figsize=(18, 14))
models = [r['model'] for r in results]
metrics = ['accuracy', 'precision', 'recall', 'f1']
metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#27ae60', '#2980b9', '#8e44ad', '#c0392b', '#f39c12']

for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
    ax = axes[idx // 2, idx % 2]
    values = [r[metric] * 100 for r in results]
    bars = ax.bar(models, values, color=colors[:len(models)], alpha=0.85, edgecolor='black', linewidth=2.5)
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1.5,
               f'**{val:.2f}%**', ha='center', va='bottom', fontweight='black', fontsize=18)
    
    ax.set_ylabel(f'{name} (%)', fontweight='black', fontsize=18)
    ax.set_ylim(0, 105)
    ax.set_title(f'**{name} Comparison**', fontweight='black', fontsize=22, pad=15)
    ax.grid(axis='y', alpha=0.4, linewidth=2)
    ax.axhline(y=90, color='red', linestyle='--', linewidth=2.5, label='90% Target')
    ax.legend(fontsize=14, frameon=True, shadow=True)
    ax.tick_params(axis='both', labelsize=15, width=2.5)
    
    for label in ax.get_xticklabels():
        label.set_fontweight('black')
        label.set_fontsize(16)

plt.tight_layout()
plt.savefig(f'{output_dir}/model_comparison.png', bbox_inches='tight', dpi=300)
print("[OK] model_comparison.png")
plt.close()

# 2. Confusion Matrices (2x3 grid with ensemble)
fig, axes = plt.subplots(2, 3, figsize=(26, 18))

for idx, result in enumerate(results):
    ax = axes[idx // 3, idx % 3]
    cm = result['confusion_matrix']
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='RdYlGn',
               xticklabels=class_names, yticklabels=class_names,
               ax=ax, cbar_kws={'label': '**Percentage (%)**'},
               linewidths=3.5, linecolor='black',
               annot_kws={'fontsize': 14, 'fontweight': 'black'},
               vmin=0, vmax=100)
    
    ax.set_title(f'**{result["model"]} - {result["accuracy"]*100:.2f}%**',
                fontweight='black', fontsize=22, pad=20)
    ax.set_xlabel('**Predicted**', fontweight='black', fontsize=18)
    ax.set_ylabel('**True**', fontweight='black', fontsize=18)
    ax.tick_params(axis='both', labelsize=14, width=2.5)
    
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('black')

# Hide last subplot if odd number
if len(results) % 3 != 0:
    axes.flatten()[-1].axis('off')

plt.tight_layout()
plt.savefig(f'{output_dir}/confusion_matrices.png', bbox_inches='tight', dpi=300)
print("[OK] confusion_matrices.png")
plt.close()

# 3. Per-Class Performance
fig, ax = plt.subplots(figsize=(20, 10))

perf_data = []
for result in results:
    perf_data.append(result['f1_per_class'] * 100)

perf_df = pd.DataFrame(perf_data, index=[r['model'] for r in results], columns=class_names)

sns.heatmap(perf_df, annot=True, fmt='.1f', cmap='RdYlGn',
           cbar_kws={'label': '**F1-Score (%)**'},
           linewidths=4, linecolor='black',
           annot_kws={'fontsize': 16, 'fontweight': 'black'},
           vmin=0, vmax=100)

ax.set_title('**Per-Class F1-Score Heatmap**', fontweight='black', fontsize=26, pad=25)
ax.set_xlabel('**Fault Class**', fontweight='black', fontsize=20)
ax.set_ylabel('**Model**', fontweight='black', fontsize=20)
ax.tick_params(axis='both', labelsize=16, width=3)

for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontweight('black')

plt.tight_layout()
plt.savefig(f'{output_dir}/perclass_performance.png', bbox_inches='tight', dpi=300)
print("[OK] perclass_performance.png")
plt.close()

# 4. Performance Table
fig, ax = plt.subplots(figsize=(18, 8))
ax.axis('off')

table_data = []
for result in results:
    table_data.append([
        result['model'],
        f"{result['accuracy']*100:.2f}%",
        f"{result['precision']*100:.2f}%",
        f"{result['recall']*100:.2f}%",
        f"{result['f1']*100:.2f}%"
    ])

table = ax.table(cellText=table_data,
                colLabels=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
                cellLoc='center',
                loc='center',
                colWidths=[0.15, 0.15, 0.15, 0.15, 0.15])

table.auto_set_font_size(False)
table.set_fontsize(18)
table.scale(1, 4)

for i in range(5):
    cell = table[(0, i)]
    cell.set_facecolor('#1a1a1a')
    cell.set_text_props(weight='black', color='white', fontsize=20)

colors_table = ['#ecf0f1', '#ffffff']
for i in range(1, len(table_data) + 1):
    for j in range(5):
        cell = table[(i, j)]
        cell.set_facecolor(colors_table[i % 2])
        cell.set_text_props(weight='black', fontsize=18)

ax.set_title('**Model Performance Summary**', fontweight='black', fontsize=28, pad=30)

plt.tight_layout()
plt.savefig(f'{output_dir}/performance_table.png', bbox_inches='tight', dpi=300)
print("[OK] performance_table.png")
plt.close()

# Final Summary
print(f"\n{'='*80}")
print("**FINAL RESULTS**")
print(f"{'='*80}\n")

for result in results:
    status = "✓✓" if result['accuracy'] >= 0.90 else "✓"
    print(f"{status} **{result['model']:12s}**: Acc={result['accuracy']*100:.2f}%, F1={result['f1']*100:.2f}%")

best_model = max(results, key=lambda x: x['accuracy'])
print(f"\n**✓✓ BEST: {best_model['model']} - {best_model['accuracy']*100:.2f}% ACCURACY**")
print(f"\n**✓✓ Results: {output_dir}/**")
print("="*80 + "\n")
