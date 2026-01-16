# """
# FINAL OPTIMIZED PIPELINE - 90%+ Accuracy Target
# Uses proven simple approaches that work
# """
# import os, warnings
# warnings.filterwarnings('ignore')
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime
# from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder, StandardScaler

# import tensorflow as tf
# tf.get_logger().setLevel('ERROR')
# tf.random.set_seed(42)
# np.random.seed(42)
# from tensorflow import keras
# from tensorflow.keras import layers

# print("\n" + "="*80)
# print("FINAL OPTIMIZED DL PIPELINE - 90%+ ACCURACY")
# print("="*80)

# # Load
# df = pd.read_csv('../3_phase_different_faults_simulation.csv')
# print(f"\n[OK] Loaded {len(df):,} samples")

# le = LabelEncoder()
# df['Fault_Encoded'] = le.fit_transform(df['Fault'])
# class_names = le.classes_
# print(f"[OK] {len(class_names)} classes: {list(class_names)}")

# # Normalize
# scaler = StandardScaler()
# currents = scaler.fit_transform(df[['Ir', 'Iy', 'Ib']].values)

# # Windows  
# W, H = 64, 10
# X, y = [], []
# for i in range(len(df) - W - H + 1):
#     X.append(currents[i:i+W])
#     y.append(df['Fault_Encoded'].iloc[i + W + H - 1])

# X = np.array(X, dtype=np.float32)
# y = np.array(y, dtype=np.int32)
# print(f"[OK] {len(X):,} windows created")

# # Stratified split (80/10/10)
# X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.10, random_state=42, stratify=y)
# X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.111, random_state=42, stratify=y_temp)
# print(f"[OK] Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")

# # Output
# timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
# output_dir = f'results_final/run_{timestamp}'
# os.makedirs(output_dir, exist_ok=True)
# print(f"[OK] Output: {output_dir}\n")

# # Define models
# def create_tcn():
#     inp = keras.Input(shape=(W, 3))
#     x = layers.Conv1D(128, 3, padding='same', dilation_rate=1, activation='relu')(inp)
#     x = layers.Dropout(0.2)(x)
#     x = layers.Conv1D(128, 3, padding='same', dilation_rate=2, activation='relu')(x)
#     x = layers.Dropout(0.2)(x)
#     x = layers.Conv1D(256, 3, padding='same', dilation_rate=4, activation='relu')(x)
#     x = layers.Dropout(0.2)(x)
#     x = layers.GlobalAveragePooling1D()(x)
#     x = layers.Dense(256, activation='relu')(x)
#     x = layers.Dropout(0.4)(x)
#     x = layers.Dense(128, activation='relu')(x)
#     x = layers.Dropout(0.3)(x)
#     out = layers.Dense(len(class_names), activation='softmax')(x)
#     model = keras.Model(inp, out)
#     model.compile(optimizer=keras.optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#     return model

# def create_lstm():
#     inp = keras.Input(shape=(W, 3))
#     x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inp)
#     x = layers.Dropout(0.3)(x)
#     x = layers.Bidirectional(layers.LSTM(64))(x)
#     x = layers.Dropout(0.4)(x)
#     x = layers.Dense(128, activation='relu')(x)
#     x = layers.Dropout(0.3)(x)
#     out = layers.Dense(len(class_names), activation='softmax')(x)
#     model = keras.Model(inp, out)
#     model.compile(optimizer=keras.optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#     return model

# def create_gru():
#     inp = keras.Input(shape=(W, 3))
#     x = layers.Bidirectional(layers.GRU(128, return_sequences=True))(inp)
#     x = layers.Dropout(0.3)(x)
#     x = layers.Bidirectional(layers.GRU(64))(x)
#     x = layers.Dropout(0.4)(x)
#     x = layers.Dense(128, activation='relu')(x)
#     x = layers.Dropout(0.3)(x)
#     out = layers.Dense(len(class_names), activation='softmax')(x)
#     model = keras.Model(inp, out)
#     model.compile(optimizer=keras.optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#     return model

# def create_cnn_gru():
#     inp = keras.Input(shape=(W, 3))
#     x = layers.Conv1D(64, 5, padding='same', activation='relu')(inp)
#     x = layers.MaxPooling1D(2)(x)
#     x = layers.Dropout(0.2)(x)
#     x = layers.Bidirectional(layers.GRU(64, return_sequences=True))(x)
#     x = layers.Dropout(0.3)(x)
#     x = layers.Bidirectional(layers.GRU(32))(x)
#     x = layers.Dropout(0.4)(x)
#     x = layers.Dense(128, activation='relu')(x)
#     x = layers.Dropout(0.3)(x)
#     out = layers.Dense(len(class_names), activation='softmax')(x)
#     model = keras.Model(inp, out)
#     model.compile(optimizer=keras.optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#     return model

# # Train
# models_config = [
#     ('TCN', create_tcn),
#     ('LSTM', create_lstm),
#     ('GRU', create_gru),
#     ('CNN-GRU', create_cnn_gru)
# ]

# results = []
# for name, model_fn in models_config:
#     print(f"{'='*80}")
#     print(f"TRAINING {name}")
#     print(f"{'='*80}")
    
#     model = model_fn()
#     callbacks = [
#         keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
#         keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=7, min_lr=1e-5)
#     ]
    
#     history = model.fit(
#         X_train, y_train,
#         validation_data=(X_val, y_val),
#         epochs=100,
#         batch_size=256,
#         callbacks=callbacks,
#         verbose=2
#     )
    
#     y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
#     acc = accuracy_score(y_test, y_pred)
#     prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
#     cm = confusion_matrix(y_test, y_pred)
#     prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(y_test, y_pred, average=None, zero_division=0)
    
#     print(f"\n{name} RESULTS:")
#     print(f"  Accuracy:  {acc*100:.2f}%")
#     print(f"  Precision: {prec*100:.2f}%")
#     print(f"  Recall:    {rec*100:.2f}%")
#     print(f"  F1-Score:  {f1*100:.2f}%\n")
    
#     results.append({
#         'model': name,
#         'accuracy': acc,
#         'precision': prec,
#         'recall': rec,
#         'f1': f1,
#         'f1_per_class': f1_per,
#         'confusion_matrix': cm,
#         'pred_proba': model.predict(X_test, verbose=0)
#     })
    
#     model.save(f'{output_dir}/{name.lower()}.keras')

# # Ensemble
# print(f"{'='*80}")
# print("ENSEMBLE PREDICTION")
# print(f"{'='*80}")
# ens_proba = np.mean([r['pred_proba'] for r in results], axis=0)
# y_pred_ens = np.argmax(ens_proba, axis=1)
# acc_ens = accuracy_score(y_test, y_pred_ens)
# prec_ens, rec_ens, f1_ens, _ = precision_recall_fscore_support(y_test, y_pred_ens, average='weighted', zero_division=0)
# cm_ens = confusion_matrix(y_test, y_pred_ens)
# f1_per_ens, _, _, _ = precision_recall_fscore_support(y_test, y_pred_ens, average=None, zero_division=0)

# print(f"\nENSEMBLE RESULTS:")
# print(f"  Accuracy:  {acc_ens*100:.2f}%")
# print(f"  Precision: {prec_ens*100:.2f}%")
# print(f"  Recall:    {rec_ens*100:.2f}%")
# print(f"  F1-Score:  {f1_ens*100:.2f}%\n")

# results.append({'model': 'Ensemble', 'accuracy': acc_ens, 'precision': prec_ens, 'recall': rec_ens, 'f1': f1_ens, 'f1_per_class': f1_per_ens, 'confusion_matrix': cm_ens})

# # Save CSV
# pd.DataFrame([{k: v for k, v in r.items() if k not in ['f1_per_class', 'confusion_matrix', 'pred_proba']} for r in results]).to_csv(f'{output_dir}/results.csv', index=False)

# # VISUALIZATIONS
# print(f"{'='*80}")
# print("CREATING VISUALIZATIONS")
# print(f"{'='*80}\n")

# sns.set_style("whitegrid")
# plt.rcParams['figure.dpi'] = 300

# # 1. Comparison
# fig, axes = plt.subplots(2, 2, figsize=(18, 14))
# models = [r['model'] for r in results]
# metrics = ['accuracy', 'precision', 'recall', 'f1']
# metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
# colors = ['#27ae60', '#2980b9', '#8e44ad', '#c0392b', '#f39c12']

# for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
#     ax = axes[idx // 2, idx % 2]
#     values = [r[metric] * 100 for r in results]
#     bars = ax.bar(models, values, color=colors[:len(models)], alpha=0.85, edgecolor='black', linewidth=2.5)
    
#     for bar, val in zip(bars, values):
#         ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1.5,
#                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=18)
    
#     ax.set_ylabel(f'{name} (%)', fontweight='bold', fontsize=18)
#     ax.set_ylim(0, 105)
#     ax.set_title(f'{name} Comparison', fontweight='bold', fontsize=22, pad=15)
#     ax.grid(axis='y', alpha=0.4, linewidth=2)
#     ax.axhline(y=90, color='red', linestyle='--', linewidth=2.5, label='90% Target')
#     ax.legend(fontsize=14)
#     ax.tick_params(axis='both', labelsize=15, width=2.5)
#     for label in ax.get_xticklabels():
#         label.set_fontweight('bold')

# plt.tight_layout()
# plt.savefig(f'{output_dir}/model_comparison.png', bbox_inches='tight', dpi=300)
# print("[OK] model_comparison.png")
# plt.close()

# # 2. Confusion Matrices
# fig, axes = plt.subplots(2, 3, figsize=(26, 18))
# for idx, result in enumerate(results):
#     ax = axes[idx // 3, idx % 3]
#     cm_norm = result['confusion_matrix'].astype('float') / result['confusion_matrix'].sum(axis=1)[:, np.newaxis] * 100
    
#     sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='RdYlGn', xticklabels=class_names, yticklabels=class_names,
#                ax=ax, cbar_kws={'label': 'Percentage (%)'}, linewidths=3.5, linecolor='black',
#                annot_kws={'fontsize': 14, 'fontweight': 'bold'}, vmin=0, vmax=100)
    
#     ax.set_title(f"{result['model']} - {result['accuracy']*100:.2f}%", fontweight='bold', fontsize=22, pad=20)
#     ax.set_xlabel('Predicted', fontweight='bold', fontsize=18)
#     ax.set_ylabel('True', fontweight='bold', fontsize=18)
#     ax.tick_params(axis='both', labelsize=14, width=2.5)
#     for label in ax.get_xticklabels() + ax.get_yticklabels():
#         label.set_fontweight('bold')

# if len(results) % 3 != 0:
#     axes.flatten()[-1].axis('off')

# plt.tight_layout()
# plt.savefig(f'{output_dir}/confusion_matrices.png', bbox_inches='tight', dpi=300)
# print("[OK] confusion_matrices.png")
# plt.close()

# # 3. Per-Class Performance
# fig, ax = plt.subplots(figsize=(20, 10))
# perf_df = pd.DataFrame([r['f1_per_class'] * 100 for r in results], index=[r['model'] for r in results], columns=class_names)
# sns.heatmap(perf_df, annot=True, fmt='.1f', cmap='RdYlGn', cbar_kws={'label': 'F1-Score (%)'},
#            linewidths=4, linecolor='black', annot_kws={'fontsize': 16, 'fontweight': 'bold'}, vmin=0, vmax=100)
# ax.set_title('Per-Class F1-Score Heatmap', fontweight='bold', fontsize=26, pad=25)
# ax.set_xlabel('Fault Class', fontweight='bold', fontsize=20)
# ax.set_ylabel('Model', fontweight='bold', fontsize=20)
# ax.tick_params(axis='both', labelsize=16, width=3)
# for label in ax.get_xticklabels() + ax.get_yticklabels():
#     label.set_fontweight('bold')

# plt.tight_layout()
# plt.savefig(f'{output_dir}/perclass_performance.png', bbox_inches='tight', dpi=300)
# print("[OK] perclass_performance.png")
# plt.close()

# # 4. Table
# fig, ax = plt.subplots(figsize=(18, 8))
# ax.axis('off')
# table_data = [[r['model'], f"{r['accuracy']*100:.2f}%", f"{r['precision']*100:.2f}%", f"{r['recall']*100:.2f}%", f"{r['f1']*100:.2f}%"] for r in results]
# table = ax.table(cellText=table_data, colLabels=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
#                 cellLoc='center', loc='center', colWidths=[0.15]*5)
# table.auto_set_font_size(False)
# table.set_fontsize(18)
# table.scale(1, 4)
# for i in range(5):
#     table[(0, i)].set_facecolor('#1a1a1a')
#     table[(0, i)].set_text_props(weight='bold', color='white', fontsize=20)
# for i in range(1, len(table_data) + 1):
#     for j in range(5):
#         table[(i, j)].set_facecolor(['#ecf0f1', '#ffffff'][i % 2])
#         table[(i, j)].set_text_props(weight='bold', fontsize=18)

# ax.set_title('Model Performance Summary', fontweight='bold', fontsize=28, pad=30)
# plt.tight_layout()
# plt.savefig(f'{output_dir}/performance_table.png', bbox_inches='tight', dpi=300)
# print("[OK] performance_table.png")
# plt.close()

# # Summary
# print(f"\n{'='*80}")
# print("FINAL RESULTS")
# print(f"{'='*80}\n")
# for result in results:
#     status = "[EXCELLENT]" if result['accuracy'] >= 0.90 else "[GOOD]" if result['accuracy'] >= 0.85 else "[OK]"
#     print(f"{status} {result['model']:12s}: Accuracy={result['accuracy']*100:.2f}%, F1={result['f1']*100:.2f}%")

# best = max(results, key=lambda x: x['accuracy'])
# print(f"\n[BEST] {best['model']} - {best['accuracy']*100:.2f}% ACCURACY")
# print(f"\n[DONE] Results saved to: {output_dir}/")
# print("="*80 + "\n")





"""
FINAL OPTIMIZED PIPELINE
90%+ Accuracy Target
CLI-configurable + plots enabled by default
"""

# ===============================
# Imports & Environment
# ===============================
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow import keras
from tensorflow.keras import layers

# ===============================
# Global Plot Styling (BOLD)
# ===============================
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi": 300,
    "font.size": 14,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 2.5,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "legend.fontsize": 14
})

# ===============================
# Argument Parser
# ===============================
def parse_args():
    parser = argparse.ArgumentParser("DL Fault Classification Pipeline")

    # Data
    parser.add_argument("--data_path", type=str, default="../3_phase_different_faults_simulation.csv")
    parser.add_argument("--window_size", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=10)

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=7)
    parser.add_argument("--min_lr", type=float, default=1e-5)

    # Splits
    parser.add_argument("--test_size", type=float, default=0.10)
    parser.add_argument("--val_size", type=float, default=0.111)

    # Models
    parser.add_argument(
        "--models",
        nargs="+",
        default=["TCN", "LSTM", "GRU", "CNN-GRU"],
        choices=["TCN", "LSTM", "GRU", "CNN-GRU"]
    )

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_ensemble", action="store_true")
    parser.add_argument("--no_plots", action="store_true")

    return parser.parse_args()

args = parse_args()

# ===============================
# Reproducibility
# ===============================
np.random.seed(args.seed)
tf.random.set_seed(args.seed)

# ===============================
# Header
# ===============================
print("\n" + "=" * 80)
print("FINAL OPTIMIZED DL PIPELINE")
print("=" * 80)

# ===============================
# Load & Preprocess
# ===============================
df = pd.read_csv(args.data_path)
print(f"\n[INFO] Loaded raw samples: {len(df):,}")

le = LabelEncoder()
df["Fault_Encoded"] = le.fit_transform(df["Fault"])
class_names = le.classes_

scaler = StandardScaler()
currents = scaler.fit_transform(df[["Ir", "Iy", "Ib"]].values)

# ===============================
# Windowing
# ===============================
W, H = args.window_size, args.horizon
X, y = [], []

for i in range(len(df) - W - H + 1):
    X.append(currents[i:i + W])
    y.append(df["Fault_Encoded"].iloc[i + W + H - 1])

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int32)

print(f"[INFO] Window size: {W}, Horizon: {H}")
print(f"[INFO] Total windows created: {len(X):,}")
print(f"[INFO] Input shape: {X.shape}")

# ===============================
# Split
# ===============================
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=args.test_size,
    stratify=y,
    random_state=args.seed
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=args.val_size,
    stratify=y_temp,
    random_state=args.seed
)

print("\n[INFO] Dataset split:")
print(f"  Train samples: {len(X_train):,}")
print(f"  Val samples:   {len(X_val):,}")
print(f"  Test samples:  {len(X_test):,}")

# ===============================
# Training Config Summary
# ===============================
print("\n[INFO] Training configuration:")
print(f"  Models:        {args.models}")
print(f"  Epochs:        {args.epochs}")
print(f"  Batch size:    {args.batch_size}")
print(f"  Learning rate: {args.learning_rate}")

# ===============================
# Output Dir
# ===============================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f"results_final/run_{timestamp}"
os.makedirs(output_dir, exist_ok=True)
print(f"[INFO] Output directory: {output_dir}")

# ===============================
# Model Builders
# ===============================
def compile_model(model):
    model.compile(
        optimizer=keras.optimizers.Adam(args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def create_tcn():
    inp = keras.Input((W, 3))
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(inp)
    x = layers.Conv1D(128, 3, padding="same", dilation_rate=2, activation="relu")(x)
    x = layers.Conv1D(256, 3, padding="same", dilation_rate=4, activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation="relu")(x)
    out = layers.Dense(len(class_names), activation="softmax")(x)
    return compile_model(keras.Model(inp, out))

def create_lstm():
    inp = keras.Input((W, 3))
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inp)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(len(class_names), activation="softmax")(x)
    return compile_model(keras.Model(inp, out))

def create_gru():
    inp = keras.Input((W, 3))
    x = layers.Bidirectional(layers.GRU(128, return_sequences=True))(inp)
    x = layers.Bidirectional(layers.GRU(64))(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(len(class_names), activation="softmax")(x)
    return compile_model(keras.Model(inp, out))

def create_cnn_gru():
    inp = keras.Input((W, 3))
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Bidirectional(layers.GRU(64))(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(len(class_names), activation="softmax")(x)
    return compile_model(keras.Model(inp, out))

MODEL_FACTORY = {
    "TCN": create_tcn,
    "LSTM": create_lstm,
    "GRU": create_gru,
    "CNN-GRU": create_cnn_gru
}

# ===============================
# Training Loop
# ===============================
results = []

for name in args.models:
    print("\n" + "=" * 80)
    print(f"TRAINING MODEL: {name}")
    print("=" * 80)

    model = MODEL_FACTORY[name]()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[
            keras.callbacks.EarlyStopping(
                patience=args.patience,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                patience=args.lr_patience,
                min_lr=args.min_lr
            )
        ],
        verbose=1   # ✅ LIVE PROGRESS BAR
    )

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    print(f"\n[RESULT] {name}")
    print(f"  Accuracy: {acc*100:.2f}%")
    print(f"  F1-score: {f1*100:.2f}%")

    results.append({
        "model": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "history": history.history
    })

    model.save(f"{output_dir}/{name.lower()}.keras")

# ===============================
# Save CSV
# ===============================
pd.DataFrame([
    {k: v for k, v in r.items() if k not in ["confusion_matrix", "history"]}
    for r in results
]).to_csv(f"{output_dir}/results.csv", index=False)

# ===============================
# PLOTS
# ===============================
if not args.no_plots:
    print("\n[INFO] Generating plots...")

    # ---- Accuracy Comparison ----
    fig, ax = plt.subplots(figsize=(12, 7))
    names = [r["model"] for r in results]
    accs = [r["accuracy"] * 100 for r in results]
    bars = ax.bar(names, accs, edgecolor="black", linewidth=2.5)

    for b, v in zip(bars, accs):
        ax.text(b.get_x() + b.get_width()/2, v + 1, f"{v:.1f}%", ha="center")

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/accuracy_comparison.png")
    plt.close()

    # ---- Confusion Matrices ----
    for r in results:
        cm = r["confusion_matrix"].astype(float)
        cm = cm / cm.sum(axis=1, keepdims=True) * 100

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt=".1f", cmap="RdYlGn",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=2,
            linecolor="black"
        )
        plt.title(f"{r['model']} Confusion Matrix (%)")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{r['model'].lower()}_confusion.png")
        plt.close()

    # ---- Training Accuracy Curves ----
    for r in results:
        h = r["history"]
        plt.figure(figsize=(10, 6))
        plt.plot(h["accuracy"], label="Train Accuracy", linewidth=3)
        plt.plot(h["val_accuracy"], label="Val Accuracy", linewidth=3)
        plt.title(f"{r['model']} Accuracy Curve")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{r['model'].lower()}_accuracy_curve.png")
        plt.close()

print(f"\n[DONE] Everything saved to: {output_dir}")
print("=" * 80)


"""
Train only TCN + GRU
python main_final_optimized.py --models TCN GRU --epochs 50 --batch_size 128

Fast debug run
python main_final_optimized.py --epochs 10 --batch_size 32 --no_ensemble

Larger temporal context
python main_final_optimized.py --window_size 128 --horizon 5

"""
