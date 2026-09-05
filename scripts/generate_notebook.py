import nbformat as nbf

nb = nbf.v4.new_notebook()

# Cell 1: Imports
imports_code = """import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense"""

# Cell 2: Load and Prepare Data
data_prep_code = """# Define columns
cols = ['unit', 'cycle', 'setting1', 'setting2', 'setting3']
cols += [f's_{i}' for i in range(1, 22)]

# Load the training data
df = pd.read_csv('cmapss_data/train_FD001.txt', sep=r'\\s+', header=None, names=cols)

# Drop setting columns and constant sensors
drop_cols = ['setting1', 'setting2', 'setting3', 's_1', 's_5', 's_6', 's_10', 's_16', 's_18', 's_19']
df = df.drop(columns=drop_cols)

feature_cols = [c for c in df.columns if c not in ['unit', 'cycle']]

# Load the scaler fitted on healthy baseline and transform features
scaler = joblib.load('scaler.joblib')
df[feature_cols] = scaler.transform(df[feature_cols])

# Compute RUL (Remaining Useful Life) for each engine
max_cycles = df.groupby('unit')['cycle'].max()
df['RUL'] = df.apply(lambda r: max_cycles[r['unit']] - r['cycle'], axis=1)

# Define binary label (e.g., failure within 30 cycles)
df['label_binary'] = (df['RUL'] <= 30).astype(int)
"""

# Cell 3: Create Sliding Windows
window_code = """window_size = 30
X_windows = []
y_labels = []
engine_cycles = []
units = []

for unit in df['unit'].unique():
    unit_data = df[df['unit'] == unit]
    unit_features = unit_data[feature_cols].values
    unit_labels = unit_data['label_binary'].values
    unit_cycle = unit_data['cycle'].values
    
    for i in range(len(unit_features) - window_size + 1):
        X_windows.append(unit_features[i : i + window_size])
        # Label and cycle for the window correspond to the last step in the window
        y_labels.append(unit_labels[i + window_size - 1])
        engine_cycles.append(unit_cycle[i + window_size - 1])
        units.append(unit)

X_cnn = np.array(X_windows)
y_cnn = np.array(y_labels)
cycles_arr = np.array(engine_cycles)
units_arr = np.array(units)

# Flatten for Isolation Forest
X_if = X_cnn.reshape(X_cnn.shape[0], -1)

# Isolate flattened healthy baseline (windows ending at or before cycle 50)
healthy_mask = (cycles_arr <= 50)
X_if_healthy = X_if[healthy_mask]

print(f"CNN data shape: {X_cnn.shape}")
print(f"IF data shape: {X_if.shape}")
print(f"Healthy IF data shape: {X_if_healthy.shape}")
"""

# Cell 4: Train Isolation Forest
if_code = """# Train IsolationForest on the flattened healthy baseline data
iforest = IsolationForest(n_estimators=30, max_samples=256, random_state=42)
iforest.fit(X_if_healthy)
print("Isolation Forest trained.")"""

# Cell 5: Train 1D-CNN
cnn_code = """# Build Keras Sequential 1D-CNN
cnn = Sequential([
    Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(window_size, len(feature_cols))),
    MaxPooling1D(pool_size=2),
    Conv1D(filters=64, kernel_size=3, activation='relu'),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
cnn.summary()

# Train CNN on the 30-cycle windowed data using binary RUL labels
history = cnn.fit(X_cnn, y_cnn, epochs=5, batch_size=64, validation_split=0.2)"""

# Cell 6: Evaluate CNN & Plot ROC-AUC
roc_code = """# Plot ROC-AUC for the CNN
y_pred_cnn = cnn.predict(X_cnn).ravel()
fpr, tpr, _ = roc_curve(y_cnn, y_pred_cnn)
auc_val = roc_auc_score(y_cnn, y_pred_cnn)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f'CNN ROC curve (AUC = {auc_val:.3f})', color='blue')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC-AUC for 1D-CNN')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.show()"""

# Cell 7: Plot Isolation Forest Anomaly Score
if_plot_code = """# Plot Isolation Forest's anomaly score vs. engine cycles for a single test engine (Unit 1)
unit1_mask = (units_arr == 1)
X_if_unit1 = X_if[unit1_mask]
cycles_unit1 = cycles_arr[unit1_mask]

# Get anomaly scores (negating score_samples so higher means more anomalous)
anomaly_scores = -iforest.score_samples(X_if_unit1)

plt.figure(figsize=(10,5))
plt.plot(cycles_unit1, anomaly_scores, marker='.', linestyle='-', color='red')
plt.title('Isolation Forest Anomaly Score vs Engine Cycles (Unit 1)')
plt.xlabel('Engine Cycle')
plt.ylabel('Anomaly Score (Higher = More Anomalous)')
plt.axvline(x=cycles_unit1[-30], color='gray', linestyle='--', label='Actual failure threshold (-30 cycles)')
plt.legend()
plt.grid(True)
plt.show()"""

# Add cells to notebook
nb.cells = [
    nbf.v4.new_markdown_cell("# CMAPSS Analysis: Isolation Forest vs 1D-CNN"),
    nbf.v4.new_code_cell(imports_code),
    nbf.v4.new_code_cell(data_prep_code),
    nbf.v4.new_code_cell(window_code),
    nbf.v4.new_markdown_cell("## 1. Train Isolation Forest"),
    nbf.v4.new_code_cell(if_code),
    nbf.v4.new_markdown_cell("## 2. Train 1D-CNN"),
    nbf.v4.new_code_cell(cnn_code),
    nbf.v4.new_markdown_cell("## 3. Compare Models"),
    nbf.v4.new_code_cell(roc_code),
    nbf.v4.new_code_cell(if_plot_code)
]

# Write out notebook
with open('cmapss_models.ipynb', 'w') as f:
    nbf.write(nb, f)
    
print("Notebook 'cmapss_models.ipynb' generated successfully.")
