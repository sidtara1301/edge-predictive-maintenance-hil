#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Include the converted edge models
#include "../cnn_model.h"
#include "../iforest_model.h"

// Hardware Pin Definitions
#define LED_GREEN 2
#define LED_RED_CNN 3
#define LED_RED_IFOREST 4

// TFLite Micro Globals
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

// Allocate memory for the tensor arena (60KB is a safe starting point for a 1D-CNN)
constexpr int kTensorArenaSize = 60 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

// I/O Buffer for incoming serial data
const int NUM_FLOATS = 30 * 14; // 420 features
float feature_buffer[NUM_FLOATS];
byte* byte_buffer = (byte*)feature_buffer;

void setup() {
  Serial.begin(500000);
  Serial.setTimeout(1000); // 1-second timeout for readBytes
  
  // Configure LED pins
  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_RED_CNN, OUTPUT);
  pinMode(LED_RED_IFOREST, OUTPUT);
  
  tflite::InitializeTarget();
  
  // Load TFLite Model
  model = tflite::GetModel(cnn_quantized_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    while(1);
  }
  
  // Op Resolver
  static tflite::AllOpsResolver resolver;
  
  // Build Interpreter
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;
  
  // Allocate Tensors
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed");
    while(1);
  }
  
  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  
  Serial.println("Setup Complete. Waiting for 'SYNC'...");
}

void loop() {
  // Simple state machine to read the 'SYNC' header
  static int sync_state = 0;
  
  if (Serial.available() > 0) {
    char c = Serial.read();
    if (sync_state == 0 && c == 'S') sync_state++;
    else if (sync_state == 1 && c == 'Y') sync_state++;
    else if (sync_state == 2 && c == 'N') sync_state++;
    else if (sync_state == 3 && c == 'C') {
      sync_state = 0; // Found SYNC, next bytes are the payload
      
      // Read the binary float payload
      int payload_size = NUM_FLOATS * sizeof(float);
      int bytes_read = Serial.readBytes(byte_buffer, payload_size);
      
      if (bytes_read != payload_size) {
        Serial.println("Error: Timeout reading payload");
        return;
      }
      
      // ============================================
      // 1. Run Isolation Forest (Custom C++ Logic)
      // ============================================
      float iforest_score = isolation_forest_decision_function(feature_buffer);
      
      // ============================================
      // 2. Run 1D-CNN (TFLite Micro)
      // ============================================
      // Quantize incoming floats to int8_t for the INT8 model
      float input_scale = input_tensor->params.scale;
      int input_zp = input_tensor->params.zero_point;
      
      for (int i = 0; i < NUM_FLOATS; i++) {
        int8_t quantized_val = (int8_t)(feature_buffer[i] / input_scale + input_zp);
        input_tensor->data.int8[i] = quantized_val;
      }
      
      // Invoke interpreter
      if (interpreter->Invoke() != kTfLiteOk) {
        Serial.println("Error: Invoke failed");
        return;
      }
      
      // Dequantize the output probability back to float
      float output_scale = output_tensor->params.scale;
      int output_zp = output_tensor->params.zero_point;
      int8_t quantized_out = output_tensor->data.int8[0];
      float cnn_prob = (quantized_out - output_zp) * output_scale;
      
      // ============================================
      // 3. Process Results & Actuate LEDs
      // ============================================
      bool cnn_alert = (cnn_prob > 0.45f);
      bool iforest_alert = (iforest_score > -0.15f);
      
      // Turn on Red LED 1 if CNN crosses 0.45 threshold
      digitalWrite(LED_RED_CNN, cnn_alert ? HIGH : LOW);
      
      // Turn on Red LED 2 if iForest crosses -0.15 threshold
      digitalWrite(LED_RED_IFOREST, iforest_alert ? HIGH : LOW);
      
      // Turn on Green LED only if both models indicate the engine is healthy
      if (!cnn_alert && !iforest_alert) {
        digitalWrite(LED_GREEN, HIGH);
      } else {
        digitalWrite(LED_GREEN, LOW);
      }
      
      // Print results back to the Serial monitor / Python script
      Serial.print("CNN Prob: ");
      Serial.print(cnn_prob, 4);
      Serial.print(" | iForest Score: ");
      Serial.println(iforest_score, 4);
      
    } else {
      sync_state = 0; // Reset if sequence is broken
    }
  }
}
