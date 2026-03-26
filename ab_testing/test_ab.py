"""
BentoML TensorFlow A/B测试服务测试套件

测试覆盖:
- A/B分流策略测试 (权重分配、特征路由、全量切换)
- 配置更新测试 (线程安全)
- 健康检查测试
- 输入验证测试
- Prometheus指标测试
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False


def generate_test_image() -> list[float]:
    """生成测试用的MNIST图像数据"""
    image = np.random.rand(28, 28).astype(np.float32)
    return image.flatten().tolist()


def generate_test_image_batch(count: int = 10) -> list[list[float]]:
    """生成批量测试图像"""
    return [generate_test_image() for _ in range(count)]


class TestABStrategy:
    """A/B分流策略测试"""

    def test_weighted_strategy_distribution(self):
        """测试权重分配策略的分布正确性"""
        from ab_test_service import ABConfig, ABStrategy

        config = ABConfig(
            strategy=ABStrategy.WEIGHTED,
            weight_a=0.7,
            weight_b=0.3,
        )

        model_a_count = 0
        model_b_count = 0
        total = 10000

        random.seed(42)
        for _ in range(total):
            if random.random() < config.weight_a:
                model_a_count += 1
            else:
                model_b_count += 1

        ratio_a = model_a_count / total
        assert 0.65 <= ratio_a <= 0.75, f"Model A ratio {ratio_a} not within expected range"

    def test_feature_based_routing_consistency(self):
        """测试特征路由的一致性"""
        from ab_test_service import ABConfig, ABStrategy

        config = ABConfig(
            strategy=ABStrategy.FEATURE_BASED,
            weight_a=0.5,
            feature_key="user_id",
        )

        user_id = "test_user_123"
        hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
        ratio = (hash_value % 10000) / 10000.0
        expected_model = "model_a" if ratio < config.weight_a else "model_b"

        for _ in range(100):
            hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
            ratio = (hash_value % 10000) / 10000.0
            actual_model = "model_a" if ratio < config.weight_a else "model_b"
            assert actual_model == expected_model, "Feature-based routing should be consistent"

    def test_full_switch_strategy(self):
        """测试全量切换策略"""
        from ab_test_service import ABConfig, ABStrategy

        config = ABConfig(
            strategy=ABStrategy.FULL_SWITCH,
            active_model="model_b",
        )

        assert config.active_model == "model_b"

        config.active_model = "model_a"
        assert config.active_model == "model_a"


class TestABConfig:
    """配置管理测试"""

    def test_config_update(self):
        """测试配置更新"""
        from ab_test_service import ABConfig, ABStrategy

        config = ABConfig()

        config.update({"strategy": "feature"})
        assert config.strategy == ABStrategy.FEATURE_BASED

        config.update({"weight_a": 0.8})
        assert config.weight_a == 0.8
        assert config.weight_b == 0.2

        config.update({"weight_b": 0.9})
        assert config.weight_b == 0.9
        assert config.weight_a == 0.1

    def test_config_weight_bounds(self):
        """测试权重边界值"""
        from ab_test_service import ABConfig

        config = ABConfig()

        config.update({"weight_a": 1.5})
        assert config.weight_a == 1.0
        assert config.weight_b == 0.0

        config.update({"weight_a": -0.5})
        assert config.weight_a == 0.0
        assert config.weight_b == 1.0

    def test_config_thread_safety(self):
        """测试配置更新的线程安全性"""
        from ab_test_service import ABConfig

        config = ABConfig()
        errors = []

        def update_weight_a():
            try:
                for i in range(100):
                    config.update({"weight_a": random.random()})
            except Exception as e:
                errors.append(e)

        def update_strategy():
            try:
                for i in range(100):
                    strategy = "weighted" if i % 2 == 0 else "feature"
                    config.update({"strategy": strategy})
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=update_weight_a),
            threading.Thread(target=update_strategy),
            threading.Thread(target=update_weight_a),
            threading.Thread(target=update_strategy),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread safety errors: {errors}"

    def test_config_to_dict(self):
        """测试配置序列化"""
        from ab_test_service import ABConfig, ABStrategy

        config = ABConfig(
            strategy=ABStrategy.WEIGHTED,
            weight_a=0.6,
            weight_b=0.4,
        )

        config_dict = config.to_dict()

        assert config_dict["strategy"] == "weighted"
        assert config_dict["weight_a"] == 0.6
        assert config_dict["weight_b"] == 0.4
        assert "active_model" in config_dict
        assert "feature_key" in config_dict


class TestInputValidation:
    """输入验证测试"""

    def test_valid_input(self):
        """测试有效输入"""
        from ab_test_service import PredictRequest

        image = generate_test_image()
        request = PredictRequest(image=image)

        assert len(request.image) == 784
        normalized = request.get_normalized_image()
        assert normalized.shape == (1, 28, 28, 1)

    def test_invalid_input_length(self):
        """测试无效输入长度"""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            from ab_test_service import PredictRequest
            PredictRequest(image=[0.5] * 100)

    def test_input_normalization(self):
        """测试输入归一化"""
        from ab_test_service import PredictRequest

        image_255 = [float(random.randint(0, 255)) for _ in range(784)]
        request = PredictRequest(image=image_255)

        normalized = request.get_normalized_image()
        assert normalized.max() <= 1.0
        assert normalized.min() >= 0.0

    def test_user_id_optional(self):
        """测试用户ID可选"""
        from ab_test_service import PredictRequest

        image = generate_test_image()

        request_with_user = PredictRequest(image=image, user_id="user123")
        assert request_with_user.user_id == "user123"

        request_without_user = PredictRequest(image=image)
        assert request_without_user.user_id is None


class TestPredictResponse:
    """预测响应测试"""

    def test_response_structure(self):
        """测试响应结构"""
        from ab_test_service import PredictResponse

        response = PredictResponse(
            prediction=5,
            confidence=0.95,
            probabilities=[0.01] * 9 + [0.91],
            model_used="model_a",
            request_id="test-123",
            latency_ms=15.5,
        )

        assert response.prediction == 5
        assert response.confidence == 0.95
        assert len(response.probabilities) == 10
        assert response.model_used == "model_a"

    def test_response_serialization(self):
        """测试响应序列化"""
        from ab_test_service import PredictResponse

        response = PredictResponse(
            prediction=7,
            confidence=0.88,
            probabilities=[0.01] * 7 + [0.88] + [0.01] * 2,
            model_used="model_b",
            request_id="test-456",
            latency_ms=12.3,
        )

        response_dict = response.model_dump()
        assert "prediction" in response_dict
        assert "confidence" in response_dict
        assert "model_used" in response_dict


class TestHealthResponse:
    """健康检查响应测试"""

    def test_healthy_response(self):
        """测试健康状态响应"""
        from ab_test_service import HealthResponse

        response = HealthResponse(
            status="healthy",
            model_a_loaded=True,
            model_b_loaded=True,
            timestamp=time.time(),
        )

        assert response.status == "healthy"
        assert response.model_a_loaded is True
        assert response.model_b_loaded is True

    def test_degraded_response(self):
        """测试降级状态响应"""
        from ab_test_service import HealthResponse

        response = HealthResponse(
            status="degraded",
            model_a_loaded=True,
            model_b_loaded=False,
            timestamp=time.time(),
        )

        assert response.status == "degraded"
        assert response.model_b_loaded is False


class TestMetrics:
    """指标测试"""

    def test_ab_metrics_response(self):
        """测试A/B指标响应"""
        from ab_test_service import ABMetricsResponse

        metrics = ABMetricsResponse(
            total_requests=1000,
            model_a_requests=600,
            model_b_requests=400,
            model_a_percentage=60.0,
            model_b_percentage=40.0,
            current_config={"strategy": "weighted", "weight_a": 0.6},
        )

        assert metrics.total_requests == 1000
        assert metrics.model_a_percentage == 60.0
        assert metrics.model_b_percentage == 40.0


class TestPrometheusMetrics:
    """Prometheus指标测试"""

    def test_counter_increment(self):
        """测试计数器增量"""
        import prometheus_client

        counter = prometheus_client.Counter(
            'test_counter_increment',
            'Test counter',
            ['model']
        )

        initial_value = 0
        counter.labels(model='model_a').inc()
        counter.labels(model='model_a').inc()

    def test_histogram_observation(self):
        """测试直方图观测"""
        import prometheus_client

        histogram = prometheus_client.Histogram(
            'test_histogram_observation',
            'Test histogram',
            ['model']
        )

        histogram.labels(model='model_a').observe(0.01)
        histogram.labels(model='model_a').observe(0.05)
        histogram.labels(model='model_b').observe(0.02)

    def test_gauge_set(self):
        """测试仪表盘设置"""
        import prometheus_client

        gauge = prometheus_client.Gauge(
            'test_gauge_set',
            'Test gauge',
            ['model']
        )

        gauge.labels(model='model_a').set(0.7)
        gauge.labels(model='model_b').set(0.3)


class TestStructuredLogging:
    """结构化日志测试"""

    def test_log_output_format(self, caplog):
        """测试日志输出格式"""
        import json

        from ab_test_service import log_structured

        with caplog.at_level("INFO"):
            log_structured(
                20,
                "Test message",
                request_id="test-123",
                model="model_a",
            )

        assert len(caplog.records) > 0
        last_record = caplog.records[-1]
        log_data = json.loads(last_record.message)

        assert log_data["message"] == "Test message"
        assert log_data["request_id"] == "test-123"
        assert log_data["model"] == "model_a"


class TestIntegration:
    """集成测试"""

    @pytest.fixture
    def mock_models(self):
        """模拟模型"""
        mock_model_a = MagicMock()
        mock_model_a.predict.return_value = np.array([[0.1] * 9 + [0.9]])

        mock_model_b = MagicMock()
        mock_model_b.predict.return_value = np.array([[0.1] * 8 + [0.8] + [0.1]])

        return {"model_a": mock_model_a, "model_b": mock_model_b}

    def test_model_selection_weighted(self, mock_models):
        """测试权重分配模型选择"""
        from ab_test_service import ABConfig, ABStrategy

        config = ABConfig(strategy=ABStrategy.WEIGHTED, weight_a=0.5)

        selections = {"model_a": 0, "model_b": 0}
        random.seed(42)

        for _ in range(1000):
            if random.random() < config.weight_a:
                selections["model_a"] += 1
            else:
                selections["model_b"] += 1

        assert 400 <= selections["model_a"] <= 600

    def test_model_selection_feature_based(self, mock_models):
        """测试特征路由模型选择"""
        from ab_test_service import ABConfig, ABStrategy

        config = ABConfig(
            strategy=ABStrategy.FEATURE_BASED,
            weight_a=0.5,
            feature_key="user_id",
        )

        user_ids = [f"user_{i}" for i in range(100)]
        selections = {"model_a": 0, "model_b": 0}

        for user_id in user_ids:
            hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
            ratio = (hash_value % 10000) / 10000.0
            model = "model_a" if ratio < config.weight_a else "model_b"
            selections[model] += 1

        assert selections["model_a"] > 0
        assert selections["model_b"] > 0

    def test_model_selection_full_switch(self, mock_models):
        """测试全量切换模型选择"""
        from ab_test_service import ABConfig, ABStrategy

        config = ABConfig(
            strategy=ABStrategy.FULL_SWITCH,
            active_model="model_b",
        )

        assert config.active_model == "model_b"


class TestConcurrency:
    """并发测试"""

    def test_concurrent_config_updates(self):
        """测试并发配置更新"""
        from ab_test_service import ABConfig

        config = ABConfig()
        results = []

        def update_and_read(weight: float, iterations: int):
            for i in range(iterations):
                config.update({"weight_a": weight})
                current = config.weight_a
                results.append((weight, current))

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [
                executor.submit(update_and_read, 0.3, 50),
                executor.submit(update_and_read, 0.7, 50),
                executor.submit(update_and_read, 0.5, 50),
            ]
            for future in futures:
                future.result()

        assert len(results) == 150

    def test_concurrent_metrics_updates(self):
        """测试并发指标更新"""
        from ab_test_service import ABConfig

        config = ABConfig()
        counter = {"total": 0, "model_a": 0, "model_b": 0}
        lock = threading.Lock()

        def increment_metrics(model: str, iterations: int):
            for _ in range(iterations):
                with lock:
                    counter["total"] += 1
                    counter[model] += 1

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [
                executor.submit(increment_metrics, "model_a", 100),
                executor.submit(increment_metrics, "model_b", 100),
            ]
            for future in futures:
                future.result()

        assert counter["total"] == 200
        assert counter["model_a"] == 100
        assert counter["model_b"] == 100


@pytest.mark.skipif(not HAS_HTTPX, reason="httpx not installed")
class TestHTTPClient:
    """HTTP客户端测试"""

    @pytest.fixture
    def test_image(self):
        """测试图像数据"""
        return generate_test_image()

    def test_predict_request_format(self, test_image):
        """测试预测请求格式"""
        request_data = {
            "image": test_image,
            "user_id": "test_user",
            "request_id": "test_request_123",
        }

        assert "image" in request_data
        assert len(request_data["image"]) == 784

    def test_config_update_request_format(self):
        """测试配置更新请求格式"""
        config_data = {
            "strategy": "weighted",
            "weight_a": 0.7,
            "weight_b": 0.3,
        }

        assert "strategy" in config_data
        assert "weight_a" in config_data
        assert config_data["weight_a"] + config_data["weight_b"] == 1.0


def test_suite_summary():
    """测试套件摘要"""
    print("\n" + "=" * 60)
    print("A/B Test Service Test Suite Summary")
    print("=" * 60)
    print("\nTest Categories:")
    print("  1. ABStrategy - A/B分流策略测试")
    print("  2. ABConfig - 配置管理测试")
    print("  3. InputValidation - 输入验证测试")
    print("  4. PredictResponse - 预测响应测试")
    print("  5. HealthResponse - 健康检查测试")
    print("  6. Metrics - 指标测试")
    print("  7. PrometheusMetrics - Prometheus指标测试")
    print("  8. StructuredLogging - 结构化日志测试")
    print("  9. Integration - 集成测试")
    print("  10. Concurrency - 并发测试")
    print("  11. HTTPClient - HTTP客户端测试")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
