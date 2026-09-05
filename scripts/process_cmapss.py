import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
# pyrefly: ignore [missing-import]
import joblib

def main():
    # Define column names for CMAPSS data
    cols = ['unit', 'cycle', 'setting1', 'setting2', 'setting3']
    cols += [f's_{i}' for i in range(1, 22)]

    # Load the training data
    df = pd.read_csv('cmapss_data/train_FD001.txt', sep=r'\s+', header=None, names=cols)

    # 1. Drop the setting columns and the constant sensors
    drop_cols = [
        'setting1', 'setting2', 'setting3', 
        's_1', 's_5', 's_6', 's_10', 's_16', 's_18', 's_19'
    ]
    df = df.drop(columns=drop_cols)

    # We will only scale the sensor features, not the unit or cycle
    feature_cols = [c for c in df.columns if c not in ['unit', 'cycle']]

    # 2. Isolate the first 50 cycles of each engine to create a 'healthy' baseline dataset
    healthy_baseline = df[df['cycle'] <= 50].copy()

    # 3. Fit a MinMaxScaler *only* on this healthy baseline
    scaler = MinMaxScaler()
    scaler.fit(healthy_baseline[feature_cols])

    # 4. Save the scaler using joblib
    joblib.dump(scaler, 'scaler.joblib')

    # 5. Transform the entire dataset
    df[feature_cols] = scaler.transform(df[feature_cols])

    # 6. Format the scaled data into sliding windows of 30 cycles for the 1D-CNN
    window_size = 30
    
    def create_sliding_windows(df, window_size, feature_cols):
        windows = []
        for unit in df['unit'].unique():
            # Get data for this specific engine
            unit_data = df[df['unit'] == unit][feature_cols].values
            
            # Create sliding windows of size 30
            for i in range(len(unit_data) - window_size + 1):
                windows.append(unit_data[i : i + window_size])
        return np.array(windows)

    X_cnn = create_sliding_windows(df, window_size, feature_cols)
    print(f"Data shape for 1D-CNN (sliding windows): {X_cnn.shape}")
    np.save('X_cnn.npy', X_cnn)

    # 7. Flatten those same windows into 1D arrays for the Isolation Forest
    X_if = X_cnn.reshape(X_cnn.shape[0], -1)
    print(f"Data shape for Isolation Forest (flattened): {X_if.shape}")
    np.save('X_if.npy', X_if)
    
    print("Processing complete. Scaler and numpy arrays have been saved.")

if __name__ == "__main__":
    main()
