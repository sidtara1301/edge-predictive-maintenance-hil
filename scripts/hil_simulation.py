import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import joblib
import serial
import time
import struct
import os

def main():
    print("--- HIL Simulation Started ---")
    
    # Path configuration
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_data_path = os.path.join(base_dir, 'data', 'cmapss_data', 'test_FD001.txt')
    scaler_path = os.path.join(base_dir, 'models', 'scaler.joblib')
    
    if not os.path.exists(test_data_path):
        print(f"Error: Could not find {test_data_path}")
        return

    # 1. Read the test set
    cols = ['unit', 'cycle', 'setting1', 'setting2', 'setting3']
    cols += [f's_{i}' for i in range(1, 22)]
    df_test = pd.read_csv(test_data_path, sep=r'\s+', header=None, names=cols)
    
    # Drop settings and constant sensors
    drop_cols = ['setting1', 'setting2', 'setting3', 's_1', 's_5', 's_6', 's_10', 's_16', 's_18', 's_19']
    df_test = df_test.drop(columns=drop_cols)
    feature_cols = [c for c in df_test.columns if c not in ['unit', 'cycle']]
    
    # 2. Scale the data using the saved MinMaxScaler
    scaler = joblib.load(scaler_path)
    df_test[feature_cols] = scaler.transform(df_test[feature_cols])
    
    # 3. Configure UART connection
    port = '/dev/ttyUSB0'  # NOTE: Update this to match your Arduino port (e.g., 'COM3' on Windows)
    baudrate = 500000      # High baudrate for fast binary float array transmission
    
    try:
        ser = serial.Serial(port, baudrate, timeout=1)
        time.sleep(2) # Give Arduino time to auto-reset upon connection
        print(f"Connected to Arduino on {port} at {baudrate} baud.")
    except Exception as e:
        print(f"Failed to connect to {port}: {e}")
        print("Continuing in mock mode (no data will be sent over serial).")
        ser = None

    window_size = 30
    
    # 4. Stream 30-cycle windows over UART
    for unit in df_test['unit'].unique():
        print(f"\n--- Sending Data for Engine {unit} ---")
        unit_data = df_test[df_test['unit'] == unit][feature_cols].values
        
        if len(unit_data) < window_size:
            continue
            
        for i in range(len(unit_data) - window_size + 1):
            window = unit_data[i : i + window_size].flatten()
            
            if ser:
                # Pack the 420 floats as a little-endian binary payload (4 bytes per float)
                payload = struct.pack(f'<{len(window)}f', *window)
                
                # Send 'SYNC' marker followed by the binary payload
                ser.write(b'SYNC')
                ser.write(payload)
                ser.flush()
                
                # Read back the inference result from the Arduino
                while ser.in_waiting:
                    response = ser.readline().decode('utf-8', errors='ignore').strip()
                    if response:
                        print(f"Arduino [Engine {unit} | Window {i}]: {response}")
                        
            else:
                if i % 20 == 0:
                    print(f"Mock Engine {unit} | Window {i} | Sent {len(window)} features.")
            
            # The requested 100ms delay between transmissions
            time.sleep(0.100)
            
    if ser:
        ser.close()

if __name__ == "__main__":
    main()
