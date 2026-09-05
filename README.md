# Hybrid Edge AI Predictive Maintenance System

A Hardware-in-the-Loop (HIL) predictive maintenance platform demonstrating dual-model inference on edge microcontrollers. This project utilizes the NASA CMAPSS (Turbofan Engine Degradation Simulation) dataset to predict engine failure using both unsupervised and supervised machine learning techniques running directly on edge hardware.

## Architectural Design

This system intentionally contrasts two distinct machine learning paradigms optimized for constrained edge devices:

1. **Unsupervised Isolation Forest**: Trained *exclusively* on the first 50 cycles of each engine (the healthy baseline telemetry). This strict isolation prevents data leakage and ensures the model acts purely as a novelty detector, identifying degradation when engine behavior deviates from the nominal baseline. The model is translated into raw, highly-optimized C++ `if/else` statements that run flawlessly on microcontrollers without requiring any external dependencies.
2. **Supervised 1D-CNN (INT8 Quantized)**: A Keras Sequential CNN trained on 30-cycle sliding windows using binary Remaining Useful Life (RUL) labels. To deploy this on the edge, the FP32 model undergoes post-training quantization to INT8 using TensorFlow Lite, significantly reducing memory footprint and accelerating inference time on microcontrollers via TFLite Micro.

## Hardware-in-the-Loop (HIL) Data Flow

To validate the models on actual hardware, a Python simulation script reads the CMAPSS test set, scales the telemetry, packs the 30-cycle features into a raw binary payload, and broadcasts it over UART to an ESP32 (or similar microcontroller). The MCU processes the payload sequentially through both models and actuates diagnostic LEDs based on failure thresholds.

```mermaid
flowchart TD
    subgraph Host PC [Host Laptop / Workstation]
        A[NASA CMAPSS Test Set] --> B[MinMaxScaler]
        B --> C[30-Cycle Sliding Window]
        C --> D[Pack to Little-Endian Binary Payload]
        D -->|500,000 Baud UART| E
    end

    subgraph Edge Device [ESP32 Microcontroller]
        E((UART RX Buffer)) --> F{Parse 'SYNC' Header}
        F -->|Extract 420 floats| G[Input Feature Buffer]
        
        G --> H[Isolation Forest C++ Decision Function]
        G --> I[Quantize FP32 -> INT8]
        I --> J[TFLite Micro 1D-CNN Inference]
        J --> K[Dequantize INT8 -> FP32]
        
        H --> L{Thresholding Logic}
        K --> L
        
        L --> M((Red LED 1: CNN Alert))
        L --> N((Red LED 2: iForest Alert))
        L --> O((Green LED: Nominal))
        
        L -->|Transmit Scores| P((UART TX Buffer))
    end
    
    P -->|Print to Console| HostPC_Console((Host Python Console))
```

## Project Structure
* `data/`: Raw and processed CMAPSS datasets.
* `notebooks/`: Jupyter Notebook containing the training code for both models.
* `models/`: Saved `.h5`, `.joblib`, and quantized `.tflite` models.
* `scripts/`: Python scripts for data processing, notebook generation, edge conversion, and the HIL simulation broadcaster.
* `edge_deployment/`: Generated C/C++ model headers and the Arduino HIL inference sketch.

## Getting Started
1. Flash `edge_deployment/hil_inference/hil_inference.ino` to your microcontroller using the Arduino IDE. Ensure the Serial Monitor is closed.
2. Update the `port` variable in `scripts/hil_simulation.py` to match your Arduino connection.
3. Run `python scripts/hil_simulation.py` to start broadcasting telemetry.
