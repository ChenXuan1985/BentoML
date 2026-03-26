"""
BentoML TensorFlow MNIST多模型训练脚本

训练两个不同架构的MNIST模型用于A/B测试:
- Model A: 简单CNN (2层卷积 + 全连接)
- Model B: 深层CNN (4层卷积 + Dropout + BatchNorm)

使用bentoml.tensorflow.save_model()保存模型。
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import bentoml

if TYPE_CHECKING:
    from bentoml._internal.external_typing import tensorflow as tf_ext

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_mnist_data() -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """加载MNIST数据集"""
    logger.info("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    logger.info(f"Training data shape: {x_train.shape}")
    logger.info(f"Test data shape: {x_test.shape}")

    return (x_train, y_train), (x_test, y_test)


def build_model_a() -> keras.Model:
    """
    构建Model A: 简单CNN

    架构:
    - Conv2D(32, 3x3) -> MaxPool2D
    - Conv2D(64, 3x3) -> MaxPool2D
    - Flatten -> Dense(128) -> Dense(10)

    特点: 轻量级，推理速度快，适合低延迟场景
    """
    logger.info("Building Model A (Simple CNN)...")

    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1), name="input_image"),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu", name="conv1"),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool1"),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu", name="conv2"),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool2"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense1"),
            layers.Dense(10, activation="softmax", name="output"),
        ],
        name="mnist_model_a",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(f"Model A parameters: {model.count_params():,}")
    return model


def build_model_b() -> keras.Model:
    """
    构建Model B: 深层CNN

    架构:
    - Conv2D(32, 3x3) -> BatchNorm -> Conv2D(32, 3x3) -> BatchNorm -> MaxPool2D -> Dropout
    - Conv2D(64, 3x3) -> BatchNorm -> Conv2D(64, 3x3) -> BatchNorm -> MaxPool2D -> Dropout
    - Flatten -> Dense(256) -> BatchNorm -> Dropout -> Dense(10)

    特点: 更深的网络，更高的准确率，但推理时间稍长
    """
    logger.info("Building Model B (Deep CNN with BatchNorm and Dropout)...")

    inputs = layers.Input(shape=(28, 28, 1), name="input_image")

    x = layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same", name="conv1_1")(inputs)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same", name="conv1_2")(x)
    x = layers.BatchNormalization(name="bn1_2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)
    x = layers.Dropout(0.25, name="dropout1")(x)

    x = layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same", name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same", name="conv2_2")(x)
    x = layers.BatchNormalization(name="bn2_2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)
    x = layers.Dropout(0.25, name="dropout2")(x)

    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, activation="relu", name="dense1")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Dropout(0.5, name="dropout3")(x)
    outputs = layers.Dense(10, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="mnist_model_b")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(f"Model B parameters: {model.count_params():,}")
    return model


def train_model(
    model: keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 10,
    batch_size: int = 128,
) -> keras.Model:
    """训练模型"""
    logger.info(f"Training {model.name}...")

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    )

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping, reduce_lr],
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    logger.info(f"{model.name} - Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")

    return model


class MNISTModelModule(tf.Module):
    """TensorFlow Module包装器，用于保存为SavedModel格式"""

    def __init__(self, keras_model: keras.Model):
        super().__init__()
        self.model = keras_model

        self.input_spec = tf.TensorSpec(
            shape=[None, 28, 28, 1],
            dtype=tf.float32,
            name="input_image",
        )

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, 28, 28, 1], dtype=tf.float32)])
    def predict(self, inputs: tf_ext.Tensor) -> tf_ext.Tensor:
        """预测接口"""
        return self.model(inputs, training=False)

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, 28, 28, 1], dtype=tf.float32)])
    def __call__(self, inputs: tf_ext.Tensor) -> tf_ext.Tensor:
        """默认调用接口"""
        return self.predict(inputs)


def save_model_to_bentoml(
    model: keras.Model,
    model_name: str,
    metadata: dict | None = None,
) -> bentoml.Model:
    """
    使用bentoml.tensorflow.save_model保存模型

    Args:
        model: 训练好的Keras模型
        model_name: 模型名称
        metadata: 模型元数据

    Returns:
        保存的BentoML模型
    """
    logger.info(f"Saving {model_name} to BentoML model store...")

    tf_module = MNISTModelModule(model)

    signatures = {
        "predict": {"batchable": True, "batch_dim": (0, 0)},
        "__call__": {"batchable": True, "batch_dim": (0, 0)},
    }

    default_metadata = {
        "framework": "tensorflow",
        "task": "mnist_classification",
        "input_shape": [28, 28, 1],
        "num_classes": 10,
        "model_type": model_name,
    }
    if metadata:
        default_metadata.update(metadata)

    bento_model = bentoml.tensorflow.save_model(
        name=model_name,
        model=tf_module,
        signatures=signatures,
        metadata=default_metadata,
        labels={
            "framework": "tensorflow",
            "task": "classification",
            "dataset": "mnist",
        },
    )

    logger.info(f"Model saved: {bento_model.tag}")
    return bento_model


def verify_saved_model(model_name: str) -> bool:
    """验证保存的模型可以正确加载和推理"""
    logger.info(f"Verifying saved model: {model_name}...")

    try:
        model = bentoml.tensorflow.get(model_name)
        logger.info(f"Model tag: {model.tag}")
        logger.info(f"Model info: {model.info}")

        loaded_model = bentoml.tensorflow.load_model(model_name)

        test_input = np.random.rand(1, 28, 28, 1).astype(np.float32)
        result = loaded_model.predict(test_input)

        logger.info(f"Test prediction shape: {result.shape}")
        logger.info(f"Test prediction: {result}")

        return True
    except Exception as e:
        logger.error(f"Model verification failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Train MNIST models for A/B testing")
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Training batch size",
    )
    parser.add_argument(
        "--model-a-only",
        action="store_true",
        help="Only train Model A",
    )
    parser.add_argument(
        "--model-b-only",
        action="store_true",
        help="Only train Model B",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training, only save dummy models for testing",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("BentoML TensorFlow MNIST A/B Test Model Training")
    logger.info("=" * 60)

    (x_train, y_train), (x_test, y_test) = load_mnist_data()

    if args.skip_training:
        logger.info("Skipping training, creating untrained models for testing...")

        model_a = build_model_a()
        model_b = build_model_b()

        save_model_to_bentoml(
            model_a,
            "mnist_model_a",
            metadata={"trained": False, "architecture": "simple_cnn"},
        )
        save_model_to_bentoml(
            model_b,
            "mnist_model_b",
            metadata={"trained": False, "architecture": "deep_cnn"},
        )
    else:
        if not args.model_b_only:
            model_a = build_model_a()
            model_a = train_model(
                model_a, x_train, y_train, x_test, y_test,
                epochs=args.epochs, batch_size=args.batch_size,
            )
            save_model_to_bentoml(
                model_a,
                "mnist_model_a",
                metadata={"trained": True, "architecture": "simple_cnn"},
            )
            verify_saved_model("mnist_model_a:latest")

        if not args.model_a_only:
            model_b = build_model_b()
            model_b = train_model(
                model_b, x_train, y_train, x_test, y_test,
                epochs=args.epochs, batch_size=args.batch_size,
            )
            save_model_to_bentoml(
                model_b,
                "mnist_model_b",
                metadata={"trained": True, "architecture": "deep_cnn"},
            )
            verify_saved_model("mnist_model_b:latest")

    logger.info("=" * 60)
    logger.info("Training completed successfully!")
    logger.info("=" * 60)

    logger.info("\nTo list saved models:")
    logger.info("  bentoml models list")
    logger.info("\nTo serve the A/B test service:")
    logger.info("  bentoml serve ab_test_service:ABTestService")


if __name__ == "__main__":
    main()
