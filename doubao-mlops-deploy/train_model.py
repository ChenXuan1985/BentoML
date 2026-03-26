"""
模型训练脚本：使用Iris数据集训练随机森林分类器
并使用正确的bentoml.sklearn.save_model()方法保存
"""
import sys
sys.path.insert(0, '../src')

import datetime
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import bentoml
import bentoml.sklearn

def train_and_save_model():
    # 加载Iris数据集
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 训练随机森林分类器
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # 评估模型
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"模型准确率: {accuracy:.4f}")
    
    # 计算特征重要性并获取Top 3
    feature_importance = model.feature_importances_
    feature_importance_dict = dict(zip(feature_names, feature_importance))
    # 按重要性排序
    sorted_features = sorted(
        feature_importance_dict.items(),
        key=lambda x: x[1],
        reverse=True
    )
    top_3_features = [
        {"feature": name, "importance": float(imp)}
        for name, imp in sorted_features[:3]
    ]
    
    print("Top 3 特征重要性:")
    for feat in top_3_features:
        print(f"  {feat['feature']}: {feat['importance']:.4f}")
    
    # 准备metadata
    metadata = {
        "version": "1.0.0",
        "training_time": datetime.datetime.now().isoformat(),
        "accuracy": float(accuracy),
        "top_3_features": top_3_features,
        "feature_names": feature_names,
        "target_names": target_names.tolist(),
        "n_classes": len(target_names),
        "n_features": X.shape[1]
    }
    
    # 定义模型签名 - 启用predict的batchable用于自适应批处理
    signatures = {
        "predict": {
            "batchable": True,
            "batch_dim": 0,
        },
        "predict_proba": {
            "batchable": True,
            "batch_dim": 0,
        }
    }
    
    # 使用正确的方法保存模型到BentoML模型库
    # 注意: 不是使用 bentoml.models.save()，而是 bentoml.sklearn.save_model()
    saved_model = bentoml.sklearn.save_model(
        name="iris_randomforest",
        model=model,
        signatures=signatures,
        metadata=metadata,
        labels={
            "framework": "sklearn",
            "dataset": "iris",
            "model_type": "random_forest"
        }
    )
    
    print(f"\n模型已保存: {saved_model.tag}")
    print(f"模型路径: {saved_model.path}")
    
    return saved_model

if __name__ == "__main__":
    train_and_save_model()
