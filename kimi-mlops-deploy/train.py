"""
模型训练与保存脚本
修复: 使用正确的 BentoML 模型保存方法
"""

import datetime
import json
import pickle
from pathlib import Path

import bentoml
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def train_and_save_model():
    """训练随机森林模型并保存到 BentoML"""
    
    print("🚀 开始训练 Iris 分类模型...")
    
    # 加载数据
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 训练模型
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # 评估模型
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # 获取特征重要性
    importances = model.feature_importances_
    top3_indices = np.argsort(importances)[-3:][::-1]
    top3_features = [
        {"name": feature_names[i], "importance": float(importances[i])}
        for i in top3_indices
    ]
    
    # 准备元数据
    version = "1.0.0"
    training_time = datetime.datetime.now().isoformat()
    
    metadata = {
        "version": version,
        "training_time": training_time,
        "accuracy": float(accuracy),
        "top3_features": top3_features,
        "feature_names": feature_names,
        "target_names": list(target_names),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(target_names)),
        "model_type": "RandomForestClassifier",
        "sklearn_version": "1.3+"
    }
    
    print(f"✅ 模型训练完成，准确率: {accuracy:.4f}")
    print(f"📊 Top 3 特征重要性:")
    for feat in top3_features:
        print(f"   - {feat['name']}: {feat['importance']:.4f}")
    
    # 修复: 使用 bentoml.sklearn.save_model 而不是 bentoml.models.save()
    # bentoml.models.save() 是内部API，不适用于框架模型
    # 正确方法是使用框架特定的 save_model 方法
    
    # 方法1: 使用 sklearn 模块保存 (推荐)
    saved_model = bentoml.sklearn.save_model(
        "iris_classifier",
        model,
        metadata=metadata,
        signatures={
            "predict": {"batchable": True, "batch_dim": 0},
            "predict_proba": {"batchable": True, "batch_dim": 0}
        }
    )
    
    print(f"\n💾 模型已保存!")
    print(f"   - Tag: {saved_model.tag}")
    print(f"   - Path: {saved_model.path}")
    print(f"   - 元数据: {json.dumps(metadata, indent=2, ensure_ascii=False)}")
    
    # 同时保存为 pickle 作为备份
    backup_path = Path("deploy/model_backup.pkl")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    with open(backup_path, "wb") as f:
        pickle.dump({
            "model": model,
            "metadata": metadata
        }, f)
    print(f"   - 备份: {backup_path}")
    
    return saved_model.tag


if __name__ == "__main__":
    tag = train_and_save_model()
    print(f"\n🎯 模型标签: {tag}")
