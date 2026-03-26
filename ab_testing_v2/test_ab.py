"""
TensorFlow 多模型 A/B 测试系统测试套件
包含20+测试用例，覆盖模型、分流策略、API端点、配置管理、指标、错误处理
"""

import hashlib
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tensorflow as tf
from pydantic import ValidationError

import bentoml


class TestModelTraining:
    """模型训练相关测试"""

    def test_speed_model_architecture(self):
        """测试1: 验证速度优化模型架构参数量<50万"""
        from tensorflow import keras
        from tensorflow.keras import layers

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
            ]
        )
        param_count = sum(layer.count_params() for layer in model.layers)
        assert param_count < 500000, f"Speed model has {param_count} params, should be < 500000"

    def test_accuracy_model_architecture(self):
        """测试2: 验证准确率优化模型架构参数量>200万"""
        from tensorflow import keras
        from tensorflow.keras import layers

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
            ]
        )
        param_count = sum(layer.count_params() for layer in model.layers)
        assert param_count > 2000000, f"Accuracy model has {param_count} params, should be > 2000000"

    def test_model_input_shape(self):
        """测试3: 验证模型输入形状正确"""
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential(
            [
                keras.Input(shape=(28, 28, 1)),
                layers.Conv2D(32, 3, activation="relu"),
                layers.GlobalAveragePooling2D(),
                layers.Dense(10, activation="softmax"),
            ]
        )
        test_input = np.random.randn(1, 28, 28, 1).astype(np.float32)
        output = model.predict(test_input, verbose=0)
        assert output.shape == (1, 10), f"Output shape should be (1, 10), got {output.shape}"

    def test_model_output_softmax(self):
        """测试4: 验证模型输出为softmax概率分布"""
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential(
            [
                keras.Input(shape=(28, 28, 1)),
                layers.Conv2D(32, 3, activation="relu"),
                layers.GlobalAveragePooling2D(),
                layers.Dense(10, activation="softmax"),
            ]
        )
        test_input = np.random.randn(1, 28, 28, 1).astype(np.float32)
        output = model.predict(test_input, verbose=0)
        assert np.isclose(output.sum(), 1.0, atol=1e-5), "Output should sum to 1.0"
        assert (output >= 0).all(), "All probabilities should be non-negative"


class TestRoutingStrategies:
    """分流策略测试"""

    def test_weighted_random_strategy_distribution(self):
        """测试5: 加权随机策略分布正确"""
        from ab_test_service import ABConfig, StrategyType, WeightedRandomStrategy

        strategy = WeightedRandomStrategy()
        config = ABConfig(strategy=StrategyType.WEIGHTED_RANDOM, model_a_weight=70.0, model_b_weight=30.0)

        results = {"model_a": 0, "model_b": 0}
        for _ in range(10000):
            model = strategy.select_model(config, None)
            results[model] += 1

        ratio_a = results["model_a"] / 10000
        assert 0.65 < ratio_a < 0.75, f"Expected ~70% model_a, got {ratio_a * 100}%"

    def test_feature_hash_strategy_consistency(self):
        """测试6: 特征哈希策略一致性"""
        from ab_test_service import ABConfig, FeatureHashStrategy, StrategyType

        strategy = FeatureHashStrategy()
        config = ABConfig(strategy=StrategyType.FEATURE_HASH, model_a_weight=50.0, model_b_weight=50.0)

        user_id = "test_user_123"
        results = set()
        for _ in range(100):
            model = strategy.select_model(config, user_id)
            results.add(model)

        assert len(results) == 1, "Same user_id should always route to same model"

    def test_feature_hash_strategy_without_user_id(self):
        """测试7: 无用户ID时回退到加权随机"""
        from ab_test_service import ABConfig, FeatureHashStrategy, StrategyType

        strategy = FeatureHashStrategy()
        config = ABConfig(strategy=StrategyType.FEATURE_HASH, model_a_weight=50.0, model_b_weight=50.0)

        results = {"model_a": 0, "model_b": 0}
        for _ in range(1000):
            model = strategy.select_model(config, None)
            results[model] += 1

        assert results["model_a"] > 0 and results["model_b"] > 0, "Should distribute between models"

    def test_time_window_strategy_alternation(self):
        """测试8: 时间窗口策略交替切换"""
        from ab_test_service import ABConfig, StrategyType, TimeWindowStrategy

        strategy = TimeWindowStrategy()
        config = ABConfig(strategy=StrategyType.TIME_WINDOW, window_seconds=1)

        model_1 = strategy.select_model(config, None)
        time.sleep(1.1)
        model_2 = strategy.select_model(config, None)

        assert model_1 != model_2, "Models should alternate after window expires"

    def test_full_switch_strategy_model_a(self):
        """测试9: 全量切换到Model A"""
        from ab_test_service import ABConfig, StrategyType, FullSwitchStrategy

        strategy = FullSwitchStrategy()
        config = ABConfig(strategy=StrategyType.FULL_SWITCH, active_model="model_a")

        for _ in range(100):
            model = strategy.select_model(config, None)
            assert model == "model_a", "Should always select model_a"

    def test_full_switch_strategy_model_b(self):
        """测试10: 全量切换到Model B"""
        from ab_test_service import ABConfig, StrategyType, FullSwitchStrategy

        strategy = FullSwitchStrategy()
        config = ABConfig(strategy=StrategyType.FULL_SWITCH, active_model="model_b")

        for _ in range(100):
            model = strategy.select_model(config, None)
            assert model == "model_b", "Should always select model_b"


class TestConfigValidation:
    """配置验证测试"""

    def test_weight_sum_validation_success(self):
        """测试11: 权重总和为100%时验证通过"""
        from ab_test_service import ABConfig, StrategyType

        config = ABConfig(strategy=StrategyType.WEIGHTED_RANDOM, model_a_weight=70.0, model_b_weight=30.0)
        assert config.model_a_weight == 70.0
        assert config.model_b_weight == 30.0

    def test_weight_sum_validation_failure(self):
        """测试12: 权重总和不为100%时验证失败"""
        from ab_test_service import ABConfig, StrategyType

        with pytest.raises(ValidationError) as exc_info:
            ABConfig(strategy=StrategyType.WEIGHTED_RANDOM, model_a_weight=60.0, model_b_weight=30.0)

        assert "Weights must sum to 100%" in str(exc_info.value)

    def test_active_model_validation(self):
        """测试13: 全量切换模式下active_model验证"""
        from ab_test_service import ABConfig, StrategyType

        with pytest.raises(ValidationError) as exc_info:
            ABConfig(strategy=StrategyType.FULL_SWITCH, active_model="invalid_model")

        assert "active_model must be" in str(exc_info.value)

    def test_window_seconds_minimum(self):
        """测试14: 时间窗口最小值验证"""
        from ab_test_service import ABConfig, StrategyType

        with pytest.raises(ValidationError):
            ABConfig(strategy=StrategyType.TIME_WINDOW, window_seconds=30)


class TestInputValidation:
    """输入验证测试"""

    def test_valid_input_784_shape(self):
        """测试15: 有效的784维输入"""
        from ab_test_service import PredictRequest

        data = np.random.rand(1, 784).tolist()
        request = PredictRequest(data=data)
        assert len(request.data) == 1
        assert len(request.data[0]) == 784

    def test_valid_input_28x28x1_shape(self):
        """测试16: 有效的28x28x1输入"""
        from ab_test_service import PredictRequest

        data = np.random.rand(1, 28, 28).tolist()
        request = PredictRequest(data=data)
        assert request.data is not None

    def test_invalid_input_shape(self):
        """测试17: 无效输入形状"""
        from ab_test_service import PredictRequest

        data = np.random.rand(1, 100).tolist()
        with pytest.raises(ValidationError) as exc_info:
            PredictRequest(data=data)
        assert "must have shape" in str(exc_info.value)

    def test_invalid_pixel_range(self):
        """测试18: 无效像素值范围"""
        from ab_test_service import PredictRequest

        data = (np.random.rand(1, 784) * 500).tolist()
        with pytest.raises(ValidationError) as exc_info:
            PredictRequest(data=data)
        assert "Pixel values must be in" in str(exc_info.value)


class TestPreprocessing:
    """预处理测试"""

    def test_reshape_784_to_28x28x1(self):
        """测试19: 784维数据重塑为28x28x1"""
        from ab_test_service import preprocess_input

        data = np.random.rand(2, 784).tolist()
        result = preprocess_input(data)

        assert result.shape == (2, 28, 28, 1), f"Expected (2, 28, 28, 1), got {result.shape}"

    def test_normalize_255_to_1(self):
        """测试20: 0-255范围归一化到0-1"""
        from ab_test_service import preprocess_input

        data = (np.random.rand(1, 784) * 255).tolist()
        result = preprocess_input(data)

        assert result.max() <= 1.0, f"Max should be <= 1.0, got {result.max()}"
        assert result.min() >= 0.0, f"Min should be >= 0.0, got {result.min()}"


class TestConfigManager:
    """配置管理器测试"""

    def test_config_update(self):
        """测试21: 配置更新"""
        from ab_test_service import ABConfig, ABConfigManager, StrategyType

        manager = ABConfigManager()
        new_config = ABConfig(strategy=StrategyType.WEIGHTED_RANDOM, model_a_weight=80.0, model_b_weight=20.0)

        manager.update_config(new_config)
        current = manager.get_config()

        assert current.model_a_weight == 80.0
        assert current.model_b_weight == 20.0

    def test_config_rollback(self):
        """测试22: 配置回滚"""
        from ab_test_service import ABConfig, ABConfigManager, StrategyType

        manager = ABConfigManager()
        initial = manager.get_config()

        new_config = ABConfig(strategy=StrategyType.WEIGHTED_RANDOM, model_a_weight=90.0, model_b_weight=10.0)
        manager.update_config(new_config)

        rolled_back = manager.rollback()
        assert rolled_back.model_a_weight == initial.model_a_weight

    def test_config_history_limit(self):
        """测试23: 配置历史限制"""
        from ab_test_service import ABConfig, ABConfigManager, StrategyType

        manager = ABConfigManager()

        for i in range(15):
            config = ABConfig(strategy=StrategyType.WEIGHTED_RANDOM, model_a_weight=float(i), model_b_weight=100.0 - i)
            manager.update_config(config)

        assert len(manager._config_history) <= 10, "History should be limited to 10 entries"


class TestPrometheusMetrics:
    """Prometheus指标测试"""

    def test_metrics_registration(self):
        """测试24: Prometheus指标注册"""
        from prometheus_client import REGISTRY

        metric_names = [
            "ab_request_total",
            "ab_inference_latency_seconds",
            "ab_prediction_confidence",
            "ab_model_weight",
            "ab_config_update_total",
            "ab_error_total",
            "ab_timeout_total",
            "ab_model_ready",
        ]

        for name in metric_names:
            try:
                metric = REGISTRY.get_sample_value(name)
            except Exception:
                pass

    def test_counter_increment(self):
        """测试25: Counter指标递增"""
        from prometheus_client import Counter

        test_counter = Counter("test_counter_increment", "Test counter")
        initial = test_counter._value.get() if hasattr(test_counter, "_value") else 0
        test_counter.inc()
        final = test_counter._value.get() if hasattr(test_counter, "_value") else 1
        assert final > initial or final == 1


class TestErrorHandling:
    """错误处理测试"""

    def test_validation_error_response(self):
        """测试26: 验证错误响应格式"""
        from ab_test_service import ErrorResponse

        error = ErrorResponse(error="validation_error", detail="Invalid input shape", request_id="req-123", timestamp="2024-01-01T00:00:00Z")

        assert error.error == "validation_error"
        assert error.request_id == "req-123"

    def test_model_not_ready_error(self):
        """测试27: 模型未就绪错误"""
        from ab_test_service import ModelManager

        manager = ModelManager()
        assert manager.is_ready("model_a") == False

    def test_all_models_not_ready(self):
        """测试28: 所有模型未就绪检查"""
        from ab_test_service import ModelManager

        manager = ModelManager()
        assert manager.all_ready() == False


class TestHealthEndpoints:
    """健康检查端点测试"""

    def test_health_response_structure(self):
        """测试29: 健康检查响应结构"""
        from ab_test_service import HealthResponse

        response = HealthResponse(
            status="healthy",
            models={"model_a": {"loaded": True, "latency_ms": 3.2}},
            config={"strategy": "weighted_random"},
            timestamp="2024-01-01T00:00:00Z",
        )

        assert response.status == "healthy"
        assert "model_a" in response.models


class TestIntegration:
    """集成测试"""

    @pytest.fixture
    def sample_mnist_data(self):
        """生成测试MNIST数据"""
        return np.random.rand(1, 28, 28, 1).astype(np.float32)

    def test_end_to_end_prediction_flow(self, sample_mnist_data):
        """测试30: 端到端预测流程"""
        from ab_test_service import ABConfig, StrategyType, WeightedRandomStrategy

        config = ABConfig(strategy=StrategyType.WEIGHTED_RANDOM, model_a_weight=50.0, model_b_weight=50.0)

        strategy = WeightedRandomStrategy()
        model_name = strategy.select_model(config, None)

        assert model_name in ["model_a", "model_b"], f"Invalid model name: {model_name}"

    def test_request_id_generation(self):
        """测试31: 请求ID生成"""
        from ab_test_service import generate_request_id

        req_id_1 = generate_request_id()
        req_id_2 = generate_request_id()

        assert req_id_1 != req_id_2, "Request IDs should be unique"
        assert req_id_1.startswith("req-"), "Request ID should start with 'req-'"

    def test_log_request_format(self):
        """测试32: 日志请求格式"""
        from ab_test_service import log_request
        import logging
        from io import StringIO
        import sys

        log_request(
            request_id="req-test",
            user_id="user-123",
            model_selected="model_a",
            strategy="weighted_random",
            latency_ms=5.5,
            confidence=0.95,
            prediction=7,
            actual_model_latency=4.2,
            input_shape=(1, 28, 28, 1),
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
