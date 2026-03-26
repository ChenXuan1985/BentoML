"""
训练两个不同的 TensorFlow MNIST 模型用于 A/B 测试
Model A: CNN (卷积神经网络) - 高精度
Model B: DNN (全连接网络) - 基线模型
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import bentoml


def load_mnist_data():
    """加载并预处理 MNIST 数据集"""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # 归一化到 0-1 范围
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    
    # 添加通道维度 (CNN 需要)
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    
    return (x_train, y_train), (x_test, y_test)


def create_cnn_model():
    """
    创建 CNN 模型 (Model A)
    架构: Conv2D -> MaxPool -> Conv2D -> MaxPool -> Flatten -> Dense -> Dropout -> Output
    预期准确率: ~99%
    """
    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        
        # 第一层卷积
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        
        # 第二层卷积
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        
        # 全连接层
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])
    
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    return model


def create_dnn_model():
    """
    创建 DNN 模型 (Model B)
    架构: Flatten -> Dense -> Dense -> Output
    预期准确率: ~97%
    """
    model = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    return model


def train_model_a(x_train, y_train, x_test, y_test, epochs=5):
    """训练 CNN 模型 (Model A)"""
    print("=" * 60)
    print("训练 Model A: CNN (卷积神经网络)")
    print("=" * 60)
    
    model = create_cnn_model()
    model.summary()
    
    # 训练模型
    history = model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=epochs,
        validation_split=0.1,
        verbose=1,
    )
    
    # 评估模型
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nModel A - 测试准确率: {test_acc:.4f}")
    print(f"Model A - 测试损失: {test_loss:.4f}")
    
    return model, test_acc


def train_model_b(x_train, y_train, x_test, y_test, epochs=5):
    """训练 DNN 模型 (Model B)"""
    print("\n" + "=" * 60)
    print("训练 Model B: DNN (全连接网络)")
    print("=" * 60)
    
    model = create_dnn_model()
    model.summary()
    
    # 训练模型
    history = model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=epochs,
        validation_split=0.1,
        verbose=1,
    )
    
    # 评估模型
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nModel B - 测试准确率: {test_acc:.4f}")
    print(f"Model B - 测试损失: {test_loss:.4f}")
    
    return model, test_acc


def save_models(model_a, model_b):
    """使用 BentoML 保存两个模型"""
    print("\n" + "=" * 60)
    print("保存模型到 BentoML Model Store")
    print("=" * 60)
    
    # 保存 Model A (CNN)
    tag_a = bentoml.tensorflow.save_model(
        "mnist_cnn",
        model_a,
        signatures={
            "predict": {"batchable": True, "batch_dim": 0},
        },
        metadata={
            "model_type": "CNN",
            "description": "卷积神经网络 MNIST 分类器",
            "input_shape": [28, 28, 1],
            "output_shape": [10],
        },
    )
    print(f"Model A 已保存: {tag_a}")
    
    # 保存 Model B (DNN)
    tag_b = bentoml.tensorflow.save_model(
        "mnist_dnn",
        model_b,
        signatures={
            "predict": {"batchable": True, "batch_dim": 0},
        },
        metadata={
            "model_type": "DNN",
            "description": "全连接网络 MNIST 分类器",
            "input_shape": [28, 28, 1],
            "output_shape": [10],
        },
    )
    print(f"Model B 已保存: {tag_b}")
    
    return tag_a, tag_b


def verify_saved_models():
    """验证保存的模型可以正确加载和预测"""
    print("\n" + "=" * 60)
    print("验证保存的模型")
    print("=" * 60)
    
    # 加载模型
    model_a = bentoml.tensorflow.load_model("mnist_cnn:latest")
    model_b = bentoml.tensorflow.load_model("mnist_dnn:latest")
    
    # 创建测试输入
    test_input = np.random.rand(1, 28, 28, 1).astype("float32")
    
    # 测试预测
    pred_a = model_a.predict(test_input, verbose=0)
    pred_b = model_b.predict(test_input, verbose=0)
    
    print(f"Model A 预测结果: {np.argmax(pred_a)} (置信度: {np.max(pred_a):.4f})")
    print(f"Model B 预测结果: {np.argmax(pred_b)} (置信度: {np.max(pred_b):.4f})")
    print("\n模型验证成功!")


def main():
    """主函数：训练并保存两个模型"""
    print("BentoML TensorFlow MNIST A/B 测试 - 模型训练")
    print("TensorFlow 版本:", tf.__version__)
    print("BentoML 版本:", bentoml.__version__)
    
    # 加载数据
    print("\n加载 MNIST 数据集...")
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    print(f"训练集: {x_train.shape}, 测试集: {x_test.shape}")
    
    # 训练模型 A (CNN)
    model_a, acc_a = train_model_a(x_train, y_train, x_test, y_test, epochs=5)
    
    # 训练模型 B (DNN)
    model_b, acc_b = train_model_b(x_train, y_train, x_test, y_test, epochs=5)
    
    # 保存模型
    tag_a, tag_b = save_models(model_a, model_b)
    
    # 验证模型
    verify_saved_models()
    
    # 打印总结
    print("\n" + "=" * 60)
    print("训练完成总结")
    print("=" * 60)
    print(f"Model A (CNN): 准确率 = {acc_a:.4f}, Tag = {tag_a}")
    print(f"Model B (DNN): 准确率 = {acc_b:.4f}, Tag = {tag_b}")
    print("\n可以使用以下命令查看模型:")
    print("  bentoml models list")
    print("\n可以使用以下命令启动服务:")
    print("  bentoml serve ab_test_service.py:ABTestService")


if __name__ == "__main__":
    main()
