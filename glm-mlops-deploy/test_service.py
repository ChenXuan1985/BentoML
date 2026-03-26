"""
Test Suite for Iris Classification Service

Tests:
- Single prediction
- Batch prediction
- Health check
- Invalid input handling
- Model info endpoint
- Prediction distribution monitoring
"""

import pytest
import httpx
import numpy as np


BASE_URL = "http://localhost:8080"


class TestPrediction:
    """Tests for prediction endpoints."""

    def test_single_prediction(self):
        """Test single sample prediction."""
        response = httpx.post(
            f"{BASE_URL}/predict",
            json={
                "input_data": [{
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }]
            },
            timeout=30.0
        )
        assert response.status_code == 200
        result = response.json()
        assert len(result) == 1
        assert "predicted_class" in result[0]
        assert "predicted_label" in result[0]
        assert "probabilities" in result[0]
        assert result[0]["predicted_class"] == 0
        assert result[0]["predicted_label"] == "setosa"

    def test_batch_prediction(self):
        """Test batch prediction with multiple samples."""
        samples = [
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
            {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3},
            {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 4.2, "petal_width": 1.5},
        ]
        response = httpx.post(
            f"{BASE_URL}/predict",
            json={"input_data": samples},
            timeout=30.0
        )
        assert response.status_code == 200
        results = response.json()
        assert len(results) == 3
        for result in results:
            assert "predicted_class" in result
            assert "predicted_label" in result
            assert "probabilities" in result
            assert result["predicted_class"] in [0, 1, 2]

    def test_predict_single_api(self):
        """Test predict_single API with individual parameters."""
        response = httpx.post(
            f"{BASE_URL}/predict_single",
            json={
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            },
            timeout=30.0
        )
        assert response.status_code == 200
        result = response.json()
        assert "predicted_class" in result
        assert "predicted_label" in result
        assert result["predicted_label"] == "setosa"


class TestHealthCheck:
    """Tests for health check endpoints."""

    def test_health_endpoint(self):
        """Test health check endpoint."""
        response = httpx.get(f"{BASE_URL}/health", timeout=30.0)
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "healthy"
        assert result["service_name"] == "iris_classifier"
        assert result["model_loaded"] is True
        assert result["model_tag"] is not None
        assert result["memory_usage_mb"] > 0
        assert result["memory_percent"] > 0
        assert "timestamp" in result

    def test_livez_endpoint(self):
        """Test liveness probe."""
        response = httpx.get(f"{BASE_URL}/livez", timeout=30.0)
        assert response.status_code == 200

    def test_readyz_endpoint(self):
        """Test readiness probe."""
        response = httpx.get(f"{BASE_URL}/readyz", timeout=30.0)
        assert response.status_code == 200


class TestInvalidInput:
    """Tests for invalid input handling."""

    def test_negative_values(self):
        """Test that negative values are rejected."""
        response = httpx.post(
            f"{BASE_URL}/predict",
            json={
                "input_data": [{
                    "sepal_length": -1.0,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }]
            },
            timeout=30.0
        )
        assert response.status_code == 400

    def test_missing_field(self):
        """Test that missing fields are rejected."""
        response = httpx.post(
            f"{BASE_URL}/predict",
            json={
                "input_data": [{
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                }]
            },
            timeout=30.0
        )
        assert response.status_code == 400

    def test_invalid_type(self):
        """Test that invalid types are rejected."""
        response = httpx.post(
            f"{BASE_URL}/predict",
            json={
                "input_data": [{
                    "sepal_length": "not_a_number",
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }]
            },
            timeout=30.0
        )
        assert response.status_code == 400

    def test_out_of_range_values(self):
        """Test that out of range values are rejected."""
        response = httpx.post(
            f"{BASE_URL}/predict",
            json={
                "input_data": [{
                    "sepal_length": 100.0,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }]
            },
            timeout=30.0
        )
        assert response.status_code == 400

    def test_empty_batch(self):
        """Test that empty batch is rejected."""
        response = httpx.post(
            f"{BASE_URL}/predict",
            json={"input_data": []},
            timeout=30.0
        )
        assert response.status_code == 400


class TestModelInfo:
    """Tests for model info endpoint."""

    def test_model_info(self):
        """Test model info endpoint."""
        response = httpx.get(f"{BASE_URL}/model_info", timeout=30.0)
        assert response.status_code == 200
        result = response.json()
        assert "model_tag" in result
        assert "model_type" in result
        assert "accuracy" in result
        assert "top_features" in result
        assert "feature_names" in result
        assert "target_names" in result


class TestPredictionDistribution:
    """Tests for prediction distribution monitoring."""

    def test_prediction_distribution(self):
        """Test prediction distribution endpoint."""
        response = httpx.get(f"{BASE_URL}/prediction_distribution", timeout=30.0)
        assert response.status_code == 200
        result = response.json()
        assert "current_distribution" in result
        assert "expected_distribution" in result
        assert "window_size" in result
        assert "drift_threshold" in result


class TestMetrics:
    """Tests for Prometheus metrics."""

    def test_metrics_endpoint(self):
        """Test that metrics endpoint is accessible."""
        response = httpx.get(f"{BASE_URL}/metrics", timeout=30.0)
        assert response.status_code == 200
        content = response.text
        assert "iris_classifier_predictions_total" in content
        assert "iris_classifier_prediction_latency_seconds" in content
        assert "iris_classifier_batch_size" in content


def run_tests():
    """Run all tests using pytest."""
    pytest.main([__file__, "-v", "--tb=short"])


if __name__ == "__main__":
    run_tests()
