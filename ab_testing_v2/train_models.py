"""
TensorFlow MNIST 模型训练脚本
训练两个性能差异显著的模型用于A/B测试
"""

import os
import time
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import bentoml


def load_mnist_data() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    return (x_train, y_train), (x_test, y_test)


def build_speed_optimized_model() -> keras.Model:
    """
    Model A: 速度优化模型
    - 参数量 < 50万
    - 推理延迟 < 5ms
    - 轻量级架构
    """
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(10, activation="softmax"),
        ],
        name="speed_optimized_model",
    )
    return model


def build_accuracy_optimized_model() -> keras.Model:
    """
    Model B: 准确率优化模型
    - 参数量 > 200万
    - 准确率 > 99.5%
    - 深层架构 + BatchNorm + Dropout
    """
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(128, kernel_size=(3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(256, kernel_size=(3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(10, activation="softmax"),
        ],
        name="accuracy_optimized_model",
    )
    return model


def count_parameters(model: keras.Model) -> int:
    return sum(layer.count_params() for layer in model.layers)


def measure_inference_latency(model: keras.Model, x_test: np.ndarray, num_samples: int = 100) -> float:
    sample_input = x_test[:num_samples]
    _ = model.predict(sample_input, verbose=0)
    start_time = time.perf_counter()
    for _ in range(10):
        _ = model.predict(sample_input, verbose=0)
    end_time = time.perf_counter()
    avg_latency_ms = (end_time - start_time) / 10 / num_samples * 1000
    return avg_latency_ms


class TFModuleWrapper(tf.Module):
    def __init__(self, keras_model: keras.Model, name: str | None = None):
        super().__init__(name=name)
        self.model = keras_model

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, 28, 28, 1], dtype=tf.float32, name="input")])
    def predict(self, input: tf.Tensor) -> tf.Tensor:
        return self.model(input, training=False)


def save_model_to_bentoml(
    model: keras.Model,
    model_name: str,
    metadata: dict[str, Any],
) -> bentoml.Model:
    wrapped_model = TFModuleWrapper(model, name=model_name)
    bento_model = bentoml.tensorflow.save_model(
        model_name,
        wrapped_model,
        signatures={
            "predict": {
                "batchable": True,
                "batch_dim": (0, 0),
            }
        },
        metadata=metadata,
    )
    print(f"Model saved: {bento_model.tag}")
    print(f"  Path: {bento_model.path}")
    return bento_model


def train_and_save_models() -> None:
    print("=" * 60)
    print("Loading MNIST dataset...")
    print("=" * 60)
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    print(f"Training samples: {x_train.shape[0]}")
    print(f"Test samples: {x_test.shape[0]}")

    print("\n" + "=" * 60)
    print("Training Model A: Speed Optimized Model")
    print("=" * 60)
    model_a = build_speed_optimized_model()
    model_a.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    model_a.summary()
    print(f"\nTotal parameters: {count_parameters(model_a):,}")

    history_a = model_a.fit(
        x_train,
        y_train,
        batch_size=128,
        epochs=10,
        validation_split=0.1,
        verbose=1,
    )
    test_loss_a, test_acc_a = model_a.evaluate(x_test, y_test, verbose=0)
    latency_a = measure_inference_latency(model_a, x_test)
    print(f"\nModel A Results:")
    print(f"  Test Accuracy: {test_acc_a * 100:.2f}%")
    print(f"  Inference Latency: {latency_a:.2f}ms per sample")

    print("\n" + "=" * 60)
    print("Training Model B: Accuracy Optimized Model")
    print("=" * 60)
    model_b = build_accuracy_optimized_model()
    model_b.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    model_b.summary()
    print(f"\nTotal parameters: {count_parameters(model_b):,}")

    lr_scheduler = keras.callbacks.ReduceLROnPlateau(
        monitor="val_accuracy",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=10,
        restore_best_weights=True,
        verbose=1,
    )
    history_b = model_b.fit(
        x_train,
        y_train,
        batch_size=64,
        epochs=30,
        validation_split=0.1,
        callbacks=[lr_scheduler, early_stopping],
        verbose=1,
    )
    test_loss_b, test_acc_b = model_b.evaluate(x_test, y_test, verbose=0)
    latency_b = measure_inference_latency(model_b, x_test)
    print(f"\nModel B Results:")
    print(f"  Test Accuracy: {test_acc_b * 100:.2f}%")
    print(f"  Inference Latency: {latency_b:.2f}ms per sample")

    print("\n" + "=" * 60)
    print("Saving Models to BentoML")
    print("=" * 60)
    metadata_a = {
        "model_type": "speed_optimized",
        "parameter_count": count_parameters(model_a),
        "inference_latency_ms": round(latency_a, 2),
        "accuracy": round(test_acc_a, 4),
        "framework": "tensorflow",
        "input_shape": [None, 28, 28, 1],
        "output_classes": 10,
        "training_epochs": 10,
        "dataset": "MNIST",
    }
    save_model_to_bentoml(model_a, "mnist_speed_model", metadata_a)

    metadata_b = {
        "model_type": "accuracy_optimized",
        "parameter_count": count_parameters(model_b),
        "inference_latency_ms": round(latency_b, 2),
        "accuracy": round(test_acc_b, 4),
        "framework": "tensorflow",
        "input_shape": [None, 28, 28, 1],
        "output_classes": 10,
        "training_epochs": len(history_b.history["loss"]),
        "dataset": "MNIST",
    }
    save_model_to_bentoml(model_b, "mnist_accuracy_model", metadata_b)

    print("\n" + "=" * 60)
    print("Model Comparison Summary")
    print("=" * 60)
    print(f"{'Metric':<25} {'Model A (Speed)':<20} {'Model B (Accuracy)':<20}")
    print("-" * 65)
    print(f"{'Parameters':<25} {count_parameters(model_a):,<20} {count_parameters(model_b):,<20}")
    print(f"{'Test Accuracy':<25} {test_acc_a * 100:.2f}%{'':<14} {test_acc_b * 100:.2f}%")
    print(f"{'Inference Latency':<25} {latency_a:.2f}ms{'':<14} {latency_b:.2f}ms")
    print(f"{'Latency Ratio':<25} {'1.0x (baseline)':<20} {latency_b / latency_a:.2f}x")
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    train_and_save_models()
