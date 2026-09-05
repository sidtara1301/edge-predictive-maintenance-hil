import numpy as np
# pyrefly: ignore [missing-import]
import joblib
import tensorflow as tf

def c_factor(n):
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + np.euler_gamma) - 2.0 * (n - 1.0) / n

def generate_iforest_cpp(iforest):
    cpp_code = "#include <math.h>\n\n"
    
    n_estimators = len(iforest.estimators_)
    max_samples = iforest.max_samples_
    c_max_samples = c_factor(max_samples)
    
    for i, estimator in enumerate(iforest.estimators_):
        tree = estimator.tree_
        cpp_code += f"float iforest_tree_{i}(float* x) {{\n"
        
        def walk_tree(node_id, depth):
            indent = "    " * (depth + 1)
            if tree.children_left[node_id] == tree.children_right[node_id]: # Leaf
                n_node_samples = tree.n_node_samples[node_id]
                path_length = depth + c_factor(n_node_samples)
                return f"{indent}return {path_length}f;\n"
            else:
                feature = tree.feature[node_id]
                threshold = tree.threshold[node_id]
                code = f"{indent}if (x[{feature}] <= {threshold}f) {{\n"
                code += walk_tree(tree.children_left[node_id], depth + 1)
                code += f"{indent}}} else {{\n"
                code += walk_tree(tree.children_right[node_id], depth + 1)
                code += f"{indent}}}\n"
                return code
                
        cpp_code += walk_tree(0, 0)
        cpp_code += "}\n\n"
        
    cpp_code += "float isolation_forest_decision_function(float* x) {\n"
    cpp_code += "    float avg_path_length = 0.0f;\n"
    for i in range(n_estimators):
        cpp_code += f"    avg_path_length += iforest_tree_{i}(x);\n"
    
    cpp_code += f"    avg_path_length /= {n_estimators}.0f;\n"
    cpp_code += f"    float c_n = {c_max_samples}f;\n"
    cpp_code += "    float anomaly_score = pow(2.0, -avg_path_length / c_n);\n"
    cpp_code += "    float score_samples = -anomaly_score;\n"
    cpp_code += f"    return score_samples - ({iforest.offset_}f);\n"
    cpp_code += "}\n"
    
    return cpp_code

def main():
    # 1. Port the scikit-learn IsolationForest into a C++ header file
    print("--- Converting Isolation Forest ---")
    try:
        # Load the Isolation Forest model (ensure it is saved from the notebook first)
        iforest = joblib.load('iforest.joblib')
        
        # Generate custom C++ code for the Isolation Forest
        c_code = generate_iforest_cpp(iforest)
        
        with open('iforest_model.h', 'w') as f:
            f.write(c_code)
        print("Successfully saved 'iforest_model.h'")
        
    except FileNotFoundError:
        print("Error: 'iforest.joblib' not found.")
        print("Please save your IsolationForest in the notebook using: joblib.dump(iforest, 'iforest.joblib')")

    print("\n--- Converting 1D-CNN ---")
    # 2. Apply FP32-to-INT8 post-training quantization to the Keras 1D-CNN
    try:
        # Load the Keras 1D-CNN (ensure it is saved from the notebook first)
        cnn_model = tf.keras.models.load_model('cnn_model.h5')
        
        # Load the previously saved windowed data to use as the representative dataset
        X_cnn = np.load('X_cnn.npy').astype(np.float32)
        
        # Define a representative dataset generator for calibration
        def representative_data_gen():
            # Use a small subset (e.g., 500 samples) to calibrate the INT8 dynamic ranges
            for i in range(500):
                yield [X_cnn[i:i+1]]
                
        # Initialize TFLite Converter
        converter = tf.lite.TFLiteConverter.from_keras_model(cnn_model)
        
        # Set optimization strategy for post-training quantization
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Assign the representative dataset generator
        converter.representative_dataset = representative_data_gen
        
        # Ensure that if any ops can't be quantized, the converter throws an error
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        
        # Set input and output tensors to int8 for full integer edge compatibility
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        
        # Convert the model
        tflite_quant_model = converter.convert()
        
        with open('cnn_quantized.tflite', 'wb') as f:
            f.write(tflite_quant_model)
        print("Successfully saved 'cnn_quantized.tflite'")
        
    except FileNotFoundError:
        print("Error: 'cnn_model.h5' or 'X_cnn.npy' not found.")
        print("Please save your Keras model in the notebook using: cnn.save('cnn_model.h5')")
    except Exception as e:
        print(f"An error occurred during CNN conversion: {e}")

if __name__ == "__main__":
    main()
