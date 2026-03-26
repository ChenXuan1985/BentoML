"""
train_models.py - 训练并保存2个不同的TensorFlow MNIST模型

本脚本训练两个不同结构的MNIST分类模型：
- Model A: 简单的多层感知器(MLP)，推理速度快
- Model B: 卷积神经网络(CNN)，准确率更高

使用bentoml.tensorflow.save_model()保存模型供BentoML服务使用。
"""

import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras.utils import to_categorical
import bentoml
import numpy as np

def load_and_preprocess_data():
    """加载并预处理MNIST数据集"""
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # 归一化像素值到[0, 1]范围
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # 将标签转换为one-hot编码
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    return (x_train, y_train), (x_test, y_test)

def create_model_a_mlp():
    """创建Model A: 多层感知器(MLP) - 推理速度快"""
    model = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(10, activation='softmax')
    ], name='mnist_mlp_model')
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def create_model_b_cnn():
    """创建Model B: 卷积神经网络(CNN) - 准确率更高"""
    # CNN需要4D输入: (batch, height, width, channels)
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ], name='mnist_cnn_model')
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def train_and_save_model(model, model_name, x_train, y_train, x_test, y_test, epochs=5, batch_size=32):
    """训练模型并使用BentoML保存"""
    print(f"\n=== 训练模型: {model_name} ===")
    
    # 检查是否是CNN模型，如果是则需要添加通道维度
    if 'cnn' in model_name.lower() or 'conv' in model.name.lower():
        x_train_cnn = x_train[..., np.newaxis]  # (60000, 28, 28) -> (60000, 28, 28, 1)
        x_test_cnn = x_test[..., np.newaxis]
    else:
        x_train_cnn = x_train
        x_test_cnn = x_test
    
    # 训练模型
    history = model.fit(
        x_train_cnn, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=1
    )
    
    # 评估模型
    test_loss, test_acc = model.evaluate(x_test_cnn, y_test, verbose=0)
    print(f"模型 {model_name} 测试准确率: {test_acc:.4f}")
    
    # 使用BentoML保存模型
    saved_model = bentoml.tensorflow.save_model(
        model_name,
        model,
        labels={
            "type": model_name,
            "accuracy": f"{test_acc:.4f}",
            "dataset": "mnist"
        },
        metadata={
            "test_accuracy": float(test_acc),
            "test_loss": float(test_loss),
            "epochs": epochs,
            "batch_size": batch_size,
            "input_shape": model.input_shape,
            "output_shape": model.output_shape
        }
    )
    print(f"模型已保存到BentoML: {saved_model.tag}")
    
    return saved_model, test_acc

def main():
    print("=== 开始训练MNIST分类模型 ===")
    
    # 加载数据
    print("\n1. 加载并预处理数据...")
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    print(f"训练集形状: x_train={x_train.shape}, y_train={y_train.shape}")
    print(f"测试集形状: x_test={x_test.shape}, y_test={y_test.shape}")
    
    # 训练并保存Model A (MLP)
    print("\n2. 训练Model A - MLP模型...")
    model_a = create_model_a_mlp()
    model_a.summary()
    saved_model_a, acc_a = train_and_save_model(
        model_a, 
        "mnist_model_a", 
        x_train, y_train, 
        x_test, y_test,
        epochs=5
    )
    
    # 训练并保存Model B (CNN)
    print("\n3. 训练Model B - CNN模型...")
    model_b = create_model_b_cnn()
    model_b.summary()
    saved_model_b, acc_b = train_and_save_model(
        model_b, 
        "mnist_model_b", 
        x_train, y_train, 
        x_test, y_test,
        epochs=5
    )
    
    # 打印总结
    print("\n=== 训练完成总结 ===")
    print(f"Model A (MLP) 准确率: {acc_a:.4f}")
    print(f"Model B (CNN) 准确率: {acc_b:.4f}")
    print(f"Model A Tag: {saved_model_a.tag}")
    print(f"Model B Tag: {saved_model_b.tag}")
    
    # 列出已保存的模型
    print("\n=== 已保存的BentoML模型 ===")
    bentoml.models.list()

if __name__ == "__main__":
    main()