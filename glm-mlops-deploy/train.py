"""
Iris Random Forest Classifier Training Script

This script trains a RandomForest classifier on the Iris dataset and saves it
using BentoML's correct model saving API.

FIX: Use bentoml.sklearn.save_model() instead of bentoml.models.save()
The incorrect way: bentoml.models.save() - This doesn't exist for sklearn models
The correct way: bentoml.sklearn.save_model() - This is the proper API for sklearn models
"""

import datetime
import json
from typing import Dict, List, Tuple

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import bentoml


def get_feature_importance(
    model: RandomForestClassifier, feature_names: List[str]
) -> List[Tuple[str, float]]:
    """Get feature importance sorted by importance value."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    return [(feature_names[i], float(importances[i])) for i in indices[:3]]


def train_and_save_model() -> bentoml.Model:
    """Train a RandomForest classifier on Iris dataset and save to BentoML model store."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=42,
    )
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    top_features = get_feature_importance(model, feature_names)

    metadata = {
        "version": "1.0.0",
        "training_time": datetime.datetime.now().isoformat(),
        "accuracy": float(accuracy),
        "top_features": [
            {"name": name, "importance": importance} for name, importance in top_features
        ],
        "feature_names": list(feature_names),
        "target_names": list(target_names),
        "model_type": "RandomForestClassifier",
        "n_estimators": 100,
        "max_depth": 3,
    }

    saved_model = bentoml.sklearn.save_model(
        "iris_classifier",
        model,
        signatures={
            "predict": {"batchable": True},
            "predict_proba": {"batchable": True},
        },
        labels={
            "owner": "ml-team",
            "stage": "production",
        },
        metadata=metadata,
    )

    print(f"Model saved: {saved_model}")
    print(f"Model tag: {saved_model.tag}")
    print(f"Model metadata: {json.dumps(metadata, indent=2)}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Top 3 features: {top_features}")

    return saved_model


if __name__ == "__main__":
    train_and_save_model()
