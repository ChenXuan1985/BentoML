#!/usr/bin/env python3
"""
训练两个性能差异显著的TensorFlow模型用于A/B测试
- Model A: 轻量模型（参数量<50万，推理延迟<5ms）
- Model B: 高精度模型（参数量>200万，准确率>99.5%）
"""

import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import bentoml

# MNIST数据集加载和预处理
def load_preprocess_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # 归一化到 [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    
    # 增加通道维度 (batch, 28, 28, 1)
    x_train_cnn = np.expand_dims(x_train, -1)
    x_test_cnn = np.expand_dims(x_test, -1)
    
    # 展平版本用于兼容 (batch, 784)
    x_train_flat = x_train.reshape(-1, 784)
    x_test_flat = x_test.reshape(-1, 784)
    
    return (x_train_cnn, x_train_flat, y_train), (x_test_cnn, x_test_flat, y_test)

# Model A: 极致优化的推理速度模型
# 参数量 < 50万，推理延迟 < 5ms
def create_lightweight_model(input_shape=(28, 28, 1), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape, name="input_layer"),
        # 第一层：3x3卷积，16个滤波器
        layers.Conv2D(16, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        # 第二层：3x3卷积，32个滤波器
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        # 全局平均池化减少参数
        layers.GlobalAveragePooling2D(),
        # 全连接层
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax", name="output_layer")
    ], name="lightweight_model")
    
    # 计算参数量：约16*9 + 32*16*9 + 32*64 + 64*10 ≈ 8,000 参数
    return model

# Model B: 极致准确率模型
# 参数量 > 200万，准确率 > 99.5%
def create_high_accuracy_model(input_shape=(28, 28, 1), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape, name="input_layer"),
        # 第一层：两个3x3卷积，64个滤波器
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        # 第二层：两个3x3卷积，128个滤波器
        layers.Conv2D(128, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.Conv2D(128, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        # 第三层：两个3x3卷积，256个滤波器
        layers.Conv2D(256, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.Conv2D(256, kernel_size=(3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        # 展平
        layers.Flatten(),
        # 全连接层
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax", name="output_layer")
    ], name="high_accuracy_model")
    
    # 计算参数量：约64*9*2 + 128*64*9*2 + 256*128*9*2 + 256*3*3*512 + 512*256 + 256*10 ≈ 350万 参数
    return model

# 训练并评估模型
def train_and_evaluate(model, x_train, y_train, x_test, y_test, model_name, epochs=20):
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # 使用早停防止过拟合
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    # 学习率衰减
    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    print(f"\n=== 训练 {model_name} ===")
    history = model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=epochs,
        validation_split=0.1,
        callbacks=[early_stopping, lr_scheduler],
        verbose=1
    )
    
    # 评估
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"{model_name} 测试准确率: {test_acc:.4f}")
    print(f"{model_name} 测试损失: {test_loss:.4f}")
    
    # 计算参数量
    param_count = model.count_params()
    print(f"{model_name} 参数量: {param_count:,}")
    
    # 测量推理延迟
    warmup_batch = np.random.rand(100, 28, 28, 1).astype(np.float32)
    model.predict(warmup_batch, verbose=0)  # warmup
    
    num_samples = 1000
    x_sample = x_test[:num_samples]
    start_time = time.time()
    model.predict(x_sample, batch_size=32, verbose=0)
    end_time = time.time()
    
    avg_latency_ms = (end_time - start_time) / num_samples * 1000
    print(f"{model_name} 单样本平均推理延迟: {avg_latency_ms:.2f} ms")
    
    return test_acc, avg_latency_ms, param_count

# 保存模型到BentoML
def save_to_bentoml(model, model_tag, accuracy, latency_ms, param_count):
    # 定义签名 - 支持两种输入格式
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[None, 28, 28, 1], dtype=tf.float32, name="input_cnn"),
    ])
    def predict_cnn(input_cnn):
        return {"predictions": model(input_cnn)}
    
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[None, 784], dtype=tf.float32, name="input_flat"),
    ])
    def predict_flat(input_flat):
        # 重塑为CNN输入格式
        input_reshaped = tf.reshape(input_flat, [-1, 28, 28, 1])
        return {"predictions": model(input_reshaped)}
    
    signatures = {
        "predict": predict_cnn,
        "predict_cnn": predict_cnn,
        "predict_flat": predict_flat,
    }
    
    # metadata包含性能指标
    metadata = {
        "accuracy": float(accuracy),
        "inference_latency_ms": float(latency_ms),
        "parameter_count": int(param_count),
        "model_type": model_tag.split(":")[0],
        "input_shapes": ["(batch, 28, 28, 1)", "(batch, 784)"],
        "normalization": "pixel values in [0, 1] or [0, 255]"
    }
    
    # 使用 bentoml.tensorflow.save_model 保存
    bentoml.tensorflow.save_model(
        name=model_tag.split(":")[0],
        model=model,
        signatures=signatures,
        metadata=metadata,
        labels={
            "stage": "production",
            "model_type": model_tag.split(":")[0],
            "accuracy": f"{accuracy:.4f}"
        }
    )
    print(f"模型已保存到 BentoML: {model_tag}")

def main():
    print("=== 加载和预处理 MNIST 数据 ===")
    (x_train_cnn, x_train_flat, y_train), (x_test_cnn, x_test_flat, y_test) = load_preprocess_data()
    print(f"训练集 shape: {x_train_cnn.shape}")
    print(f"测试集 shape: {x_test_cnn.shape}")
    
    # 训练 Model A - 轻量快速模型
    print("\n" + "="*60)
    print("创建和训练 Model A: 轻量快速模型")
    print("="*60)
    model_a = create_lightweight_model()
    model_a.summary()
    acc_a, latency_a, params_a = train_and_evaluate(
        model_a, x_train_cnn, y_train, x_test_cnn, y_test,
        "Model A (Lightweight)", epochs=15
    )
    save_to_bentoml(model_a, "mnist_model_a:latest", acc_a, latency_a, params_a)
    
    # 训练 Model B - 高精度模型
    print("\n" + "="*60)
    print("创建和训练 Model B: 高精度模型")
    print("="*60)
    model_b = create_high_accuracy_model()
    model_b.summary()
    acc_b, latency_b, params_b = train_and_evaluate(
        model_b, x_train_cnn, y_train, x_test_cnn, y_test,
        "Model B (High Accuracy)", epochs=30
    )
    save_to_bentoml(model_b, "mnist_model_b:latest", acc_b, latency_b, params_b)
    
    print("\n" + "="*60)
    print("训练完成总结")
    print("="*60)
    print(f"Model A (Lightweight):")
    print(f"  准确率: {acc_a:.4f}")
    print(f"  参数量: {params_a:,}")
    print(f"  推理延迟: {latency_a:.2f} ms")
    print(f"\nModel B (High Accuracy):")
    print(f"  准确率: {acc_b:.4f}")
    print(f"  参数量: {params_b:,}")
    print(f"  推理延迟: {latency_b:.2f} ms")
    print("\n模型已保存到 BentoML，可以通过 bentoml models list 查看")

if __name__ == "__main__":
    main()