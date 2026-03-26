"""
TensorFlow Model Training Script for A/B Testing

This script trains two TensorFlow models with significantly different performance:
- Model A (Speed): < 500K parameters, optimized for low latency inference
- Model B (Accuracy): > 2M parameters, optimized for high accuracy
"""

import os
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import bentoml


MNIST = keras.datasets.mnist
(X_train, y_train), (X_test, y_test) = MNIST.load_data()
X_train, X_test = X_train / 255.0, X_test / 255.0
X_train = X_train[..., tf.newaxis]
X_test = X_test[..., tf.newaxis]


def build_speed_model():
    """
    Build a lightweight model optimized for inference speed.
    Target: < 500K parameters, < 5ms latency
    Architecture: Single Conv2D + Global Average Pooling
    """
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(10, activation='softmax')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='speed_model')
    return model


def build_accuracy_model():
    """
    Build a deep model optimized for accuracy.
    Target: > 2M parameters, > 99.5% accuracy
    Architecture: Deep separable convolutions with residual connections
    """
    inputs = keras.Input(shape=(28, 28, 1))
    
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    
    x = depthwise_separable_block(x, filters=128)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)
    
    x = depthwise_separable_block(x, filters=256)
    x = layers.Dropout(0.3)(x)
    
    x = depthwise_separable_block(x, filters=512)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(10, activation='softmax')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='accuracy_model')
    return model


def depthwise_separable_block(x, filters):
    """Depthwise separable convolution block with residual connection"""
    residual = x
    
    x = layers.DepthwiseConv2D((3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    x = layers.Conv2D(filters, (1, 1))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    if residual.shape[-1] == filters:
        x = layers.Add()([residual, x])
    
    return x


def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum([tf.size(w).numpy() for w in model.trainable_weights]) // 2


def evaluate_latency(model, X_test, num_runs=1000):
    """Measure average inference latency in milliseconds"""
    X_sample = X_test[:32]
    
    # Warmup
    _ = model(X_sample, training=False)
    
    # Measure latency
    start_time = time.perf_counter()
    for _ in range(num_runs):
        _ = model(X_sample, training=False)
    end_time = time.perf_counter()
    
    avg_latency_ms = (end_time - start_time) / num_runs * 1000
    return avg_latency_ms


def evaluate_accuracy(model, X_test, y_test):
    """Evaluate model accuracy on test set"""
    predictions = model.predict(X_test, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    accuracy = np.mean(predicted_labels == y_test)
    return accuracy


def train_and_save_models():
    """Main training and saving pipeline"""
    
    # Train Speed Model (Model A)
    print("=" * 60)
    print("Training Speed Model (Model A)")
    print("=" * 60)
    
    speed_model = build_speed_model()
    speed_model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Speed Model Parameters: {count_parameters(speed_model):,}")
    
    speed_model.fit(
        X_train, y_train,
        epochs=3,
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )
    
    speed_accuracy = evaluate_accuracy(speed_model, X_test, y_test)
    speed_latency = evaluate_latency(speed_model, X_test)
    
    print(f"Speed Model - Accuracy: {speed_accuracy:.4f}, Latency: {speed_latency:.2f}ms")
    
    speed_metadata = {
        "model_type": "speed",
        "accuracy": float(speed_accuracy),
        "latency_ms": float(speed_latency),
        "parameters": count_parameters(speed_model),
        "description": "Optimized for low latency inference"
    }
    
    # Save Model A using bentoml.tensorflow.save_model()
    model_a_path = bentoml.tensorflow.save_model(
        "mnist_speed_model",
        speed_model,
        signatures={"serving_default": {"batchable": True}},
        metadata=speed_metadata
    )
    print(f"Model A saved to: {model_a_path}")
    
    # Train Accuracy Model (Model B)
    print("\n" + "=" * 60)
    print("Training Accuracy Model (Model B)")
    print("=" * 60)
    
    accuracy_model = build_accuracy_model()
    accuracy_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Accuracy Model Parameters: {count_parameters(accuracy_model):,}")
    
    accuracy_model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )
    
    accuracy_accuracy = evaluate_accuracy(accuracy_model, X_test, y_test)
    accuracy_latency = evaluate_latency(accuracy_model, X_test)
    
    print(f"Accuracy Model - Accuracy: {accuracy_accuracy:.4f}, Latency: {accuracy_latency:.2f}ms")
    
    accuracy_metadata = {
        "model_type": "accuracy",
        "accuracy": float(accuracy_accuracy),
        "latency_ms": float(accuracy_latency),
        "parameters": count_parameters(accuracy_model),
        "description": "Optimized for high accuracy"
    }
    
    # Save Model B using bentoml.tensorflow.save_model()
    model_b_path = bentoml.tensorflow.save_model(
        "mnist_accuracy_model",
        accuracy_model,
        signatures={"serving_default": {"batchable": True}},
        metadata=accuracy_metadata
    )
    print(f"Model B saved to: {model_b_path}")
    
    # Save metadata as JSON files for reference
    with open("model_a_metadata.json", "w") as f:
        json.dump(speed_metadata, f, indent=2)
    
    with open("model_b_metadata.json", "w") as f:
        json.dump(accuracy_metadata, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Model A (Speed): {speed_metadata['parameters']:,} params, "
          f"{speed_accuracy:.4f} accuracy, {speed_latency:.2f}ms latency")
    print(f"Model B (Accuracy): {accuracy_metadata['parameters']:,} params, "
          f"{accuracy_accuracy:.4f} accuracy, {accuracy_latency:.2f}ms latency")
    
    return model_a_path, model_b_path


if __name__ == "__main__":
    train_and_save_models()
