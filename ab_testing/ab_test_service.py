"""
BentoML TensorFlow多模型A/B测试服务

实现功能:
- 加载两个TensorFlow MNIST模型
- A/B分流策略: 权重分配、特征路由、全量切换
- API端点: /predict, /predict/model_a, /predict/model_b, /ab/config, /ab/metrics, /health
- Prometheus指标收集
- 结构化JSON日志
- 输入验证
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import prometheus_client
from pydantic import BaseModel, Field, field_validator

import bentoml
from _bentoml_sdk.models import BentoModel

if TYPE_CHECKING:
    from bentoml._internal.context import ServiceContext

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ab_test_service")


class ABStrategy(str, Enum):
    """A/B测试分流策略"""
    WEIGHTED = "weighted"
    FEATURE_BASED = "feature"
    FULL_SWITCH = "full"


@dataclass
class ABConfig:
    """A/B测试配置"""
    strategy: ABStrategy = ABStrategy.WEIGHTED
    weight_a: float = 0.5
    weight_b: float = 0.5
    active_model: str = "model_a"
    feature_key: str = "user_id"

    def update(self, data: dict[str, Any]) -> None:
        if "strategy" in data:
            self.strategy = ABStrategy(data["strategy"])
        if "weight_a" in data:
            self.weight_a = max(0.0, min(1.0, float(data["weight_a"])))
            self.weight_b = 1.0 - self.weight_a
        if "weight_b" in data:
            self.weight_b = max(0.0, min(1.0, float(data["weight_b"])))
            self.weight_a = 1.0 - self.weight_b
        if "active_model" in data:
            if data["active_model"] in ("model_a", "model_b"):
                self.active_model = data["active_model"]
        if "feature_key" in data:
            self.feature_key = data["feature_key"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "weight_a": self.weight_a,
            "weight_b": self.weight_b,
            "active_model": self.active_model,
            "feature_key": self.feature_key,
        }


ab_request_total = prometheus_client.Counter(
    'ab_request_total',
    'Total A/B test requests',
    ['model', 'strategy']
)

ab_inference_latency = prometheus_client.Histogram(
    'ab_inference_latency_seconds',
    'Model inference latency',
    ['model'],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

ab_prediction_confidence = prometheus_client.Histogram(
    'ab_prediction_confidence',
    'Model prediction confidence',
    ['model'],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

ab_model_weight = prometheus_client.Gauge(
    'ab_model_weight',
    'Current model weight configuration',
    ['model']
)

ab_config_updates = prometheus_client.Counter(
    'ab_config_updates_total',
    'Total configuration updates'
)

ab_request_errors = prometheus_client.Counter(
    'ab_request_errors_total',
    'Total request errors',
    ['error_type']
)


class PredictRequest(BaseModel):
    """预测请求模型"""
    image: list[float] = Field(
        ...,
        description="Flattened MNIST image (784 values) or 28x28 image (784 values)",
        min_length=784,
        max_length=784,
    )
    user_id: str | None = Field(
        default=None,
        description="User ID for feature-based routing"
    )
    request_id: str | None = Field(
        default=None,
        description="Optional request ID for tracing"
    )

    @field_validator('image')
    @classmethod
    def validate_image_values(cls, v: list[float]) -> list[float]:
        for i, val in enumerate(v):
            if not 0.0 <= val <= 1.0:
                if not 0 <= val <= 255:
                    raise ValueError(
                        f"Image value at index {i} is {val}, expected range [0, 1] or [0, 255]"
                    )
        return v

    def get_normalized_image(self) -> np.ndarray:
        arr = np.array(self.image, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        arr = arr.reshape(1, 28, 28, 1)
        return arr


class PredictResponse(BaseModel):
    """预测响应模型"""
    prediction: int = Field(..., description="Predicted digit class (0-9)")
    confidence: float = Field(..., description="Prediction confidence score")
    probabilities: list[float] = Field(..., description="Probability for each class")
    model_used: str = Field(..., description="Model that handled the request")
    request_id: str = Field(..., description="Request ID for tracing")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")


class ABMetricsResponse(BaseModel):
    """A/B指标响应模型"""
    total_requests: int
    model_a_requests: int
    model_b_requests: int
    model_a_percentage: float
    model_b_percentage: float
    current_config: dict[str, Any]


class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str
    model_a_loaded: bool
    model_b_loaded: bool
    timestamp: float


def log_structured(
    level: int,
    message: str,
    **kwargs: Any,
) -> None:
    """输出结构化JSON日志"""
    log_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "level": logging.getLevelName(level),
        "service": "ab_test_service",
        "message": message,
        **kwargs,
    }
    logger.log(level, json.dumps(log_data))


@bentoml.service(
    traffic={"timeout": 60},
    metrics={"enabled": True},
)
class ABTestService:
    """
    TensorFlow MNIST多模型A/B测试服务

    支持三种分流策略:
    - weighted: 按权重随机分配
    - feature: 基于用户特征一致性路由
    - full: 全量切换到指定模型
    """

    model_a = BentoModel("mnist_model_a:latest")
    model_b = BentoModel("mnist_model_b:latest")

    def __init__(self) -> None:
        self._config_lock = threading.RLock()
        self._config = ABConfig()

        self._metrics_lock = threading.Lock()
        self._total_requests = 0
        self._model_a_requests = 0
        self._model_b_requests = 0

        self._model_a_runner = None
        self._model_b_runner = None

        log_structured(
            logging.INFO,
            "ABTestService initialized",
            config=self._config.to_dict(),
        )

    def _get_model_runners(self) -> tuple[Any, Any]:
        """获取模型Runner实例"""
        if self._model_a_runner is None:
            self._model_a_runner = self.model_a.to_runner()
        if self._model_b_runner is None:
            self._model_b_runner = self.model_b.to_runner()
        return self._model_a_runner, self._model_b_runner

    def _select_model(self, request: PredictRequest) -> str:
        """根据策略选择模型"""
        with self._config_lock:
            config = self._config

            if config.strategy == ABStrategy.FULL_SWITCH:
                return config.active_model

            elif config.strategy == ABStrategy.FEATURE_BASED:
                feature_value = getattr(request, config.feature_key, None)
                if feature_value is None:
                    feature_value = request.user_id or str(uuid.uuid4())

                hash_value = int(
                    hashlib.md5(str(feature_value).encode()).hexdigest(), 16
                )
                ratio = (hash_value % 10000) / 10000.0

                return "model_a" if ratio < config.weight_a else "model_b"

            else:
                return "model_a" if random.random() < config.weight_a else "model_b"

    @contextmanager
    def _track_latency(self, model: str):
        """跟踪推理延迟"""
        start_time = time.perf_counter()
        try:
            yield
        finally:
            latency = time.perf_counter() - start_time
            ab_inference_latency.labels(model=model).observe(latency)

    def _update_metrics(self, model: str) -> None:
        """更新请求计数指标"""
        with self._metrics_lock:
            self._total_requests += 1
            if model == "model_a":
                self._model_a_requests += 1
            else:
                self._model_b_requests += 1

            ab_request_total.labels(model=model, strategy=self._config.strategy.value).inc()

    def _run_inference(
        self,
        image_array: np.ndarray,
        model_name: str,
    ) -> tuple[int, float, list[float]]:
        """执行模型推理"""
        model_ref = self.model_a if model_name == "model_a" else self.model_b
        model = bentoml.tensorflow.load_model(model_ref.tag)

        with self._track_latency(model_name):
            predictions = model.predict(image_array)

        predictions = predictions[0]
        predicted_class = int(np.argmax(predictions))
        confidence = float(predictions[predicted_class])
        probabilities = [float(p) for p in predictions]

        ab_prediction_confidence.labels(model=model_name).observe(confidence)

        return predicted_class, confidence, probabilities

    @bentoml.api(route="/predict")
    async def predict(self, request: PredictRequest) -> PredictResponse:
        """
        A/B测试预测接口

        根据配置的分流策略选择模型进行预测。
        """
        request_id = request.request_id or str(uuid.uuid4())

        try:
            image_array = request.get_normalized_image()
        except ValueError as e:
            ab_request_errors.labels(error_type="validation").inc()
            log_structured(
                logging.WARNING,
                "Input validation failed",
                request_id=request_id,
                error=str(e),
            )
            raise bentoml.exceptions.BentoMLException(
                f"Input validation failed: {e}", 400
            )

        model_name = self._select_model(request)

        log_structured(
            logging.INFO,
            "Processing prediction request",
            request_id=request_id,
            model_selected=model_name,
            strategy=self._config.strategy.value,
            user_id=request.user_id,
        )

        try:
            prediction, confidence, probabilities = self._run_inference(
                image_array, model_name
            )
        except Exception as e:
            ab_request_errors.labels(error_type="inference").inc()
            log_structured(
                logging.ERROR,
                "Inference failed",
                request_id=request_id,
                model=model_name,
                error=str(e),
            )
            raise bentoml.exceptions.BentoMLException(
                f"Inference failed: {e}", 500
            )

        self._update_metrics(model_name)

        latency_ms = 0.0

        log_structured(
            logging.INFO,
            "Prediction completed",
            request_id=request_id,
            model_used=model_name,
            prediction=prediction,
            confidence=confidence,
        )

        return PredictResponse(
            prediction=prediction,
            confidence=confidence,
            probabilities=probabilities,
            model_used=model_name,
            request_id=request_id,
            latency_ms=latency_ms,
        )

    @bentoml.api(route="/predict/model_a")
    async def predict_model_a(self, request: PredictRequest) -> PredictResponse:
        """
        强制使用Model A进行预测

        用于调试和对比测试。
        """
        request_id = request.request_id or str(uuid.uuid4())

        log_structured(
            logging.INFO,
            "Forced Model A prediction",
            request_id=request_id,
        )

        try:
            image_array = request.get_normalized_image()
        except ValueError as e:
            ab_request_errors.labels(error_type="validation").inc()
            raise bentoml.exceptions.BentoMLException(
                f"Input validation failed: {e}", 400
            )

        try:
            prediction, confidence, probabilities = self._run_inference(
                image_array, "model_a"
            )
        except Exception as e:
            ab_request_errors.labels(error_type="inference").inc()
            raise bentoml.exceptions.BentoMLException(
                f"Inference failed: {e}", 500
            )

        self._update_metrics("model_a")

        return PredictResponse(
            prediction=prediction,
            confidence=confidence,
            probabilities=probabilities,
            model_used="model_a",
            request_id=request_id,
            latency_ms=0.0,
        )

    @bentoml.api(route="/predict/model_b")
    async def predict_model_b(self, request: PredictRequest) -> PredictResponse:
        """
        强制使用Model B进行预测

        用于调试和对比测试。
        """
        request_id = request.request_id or str(uuid.uuid4())

        log_structured(
            logging.INFO,
            "Forced Model B prediction",
            request_id=request_id,
        )

        try:
            image_array = request.get_normalized_image()
        except ValueError as e:
            ab_request_errors.labels(error_type="validation").inc()
            raise bentoml.exceptions.BentoMLException(
                f"Input validation failed: {e}", 400
            )

        try:
            prediction, confidence, probabilities = self._run_inference(
                image_array, "model_b"
            )
        except Exception as e:
            ab_request_errors.labels(error_type="inference").inc()
            raise bentoml.exceptions.BentoMLException(
                f"Inference failed: {e}", 500
            )

        self._update_metrics("model_b")

        return PredictResponse(
            prediction=prediction,
            confidence=confidence,
            probabilities=probabilities,
            model_used="model_b",
            request_id=request_id,
            latency_ms=0.0,
        )

    @bentoml.api(route="/ab/config", methods=["GET"])
    async def get_config(self) -> dict[str, Any]:
        """
        获取当前A/B测试配置
        """
        with self._config_lock:
            config = self._config.to_dict()

        log_structured(
            logging.INFO,
            "Config retrieved",
            config=config,
        )

        return {
            "status": "success",
            "config": config,
        }

    @bentoml.api(route="/ab/config", methods=["PUT"])
    async def update_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """
        更新A/B测试配置

        支持更新的字段:
        - strategy: weighted | feature | full
        - weight_a: Model A权重 (0.0-1.0)
        - weight_b: Model B权重 (0.0-1.0)
        - active_model: model_a | model_b (仅full策略)
        - feature_key: 特征路由的键名 (仅feature策略)
        """
        with self._config_lock:
            old_config = self._config.to_dict()
            self._config.update(config)
            new_config = self._config.to_dict()

        ab_config_updates.inc()

        ab_model_weight.labels(model="model_a").set(self._config.weight_a)
        ab_model_weight.labels(model="model_b").set(self._config.weight_b)

        log_structured(
            logging.INFO,
            "Config updated",
            old_config=old_config,
            new_config=new_config,
        )

        return {
            "status": "success",
            "message": "Configuration updated",
            "old_config": old_config,
            "new_config": new_config,
        }

    @bentoml.api(route="/ab/metrics")
    async def get_metrics(self) -> ABMetricsResponse:
        """
        获取A/B测试统计指标
        """
        with self._metrics_lock:
            total = self._total_requests
            model_a = self._model_a_requests
            model_b = self._model_b_requests

        with self._config_lock:
            config = self._config.to_dict()

        model_a_pct = (model_a / total * 100) if total > 0 else 0.0
        model_b_pct = (model_b / total * 100) if total > 0 else 0.0

        return ABMetricsResponse(
            total_requests=total,
            model_a_requests=model_a,
            model_b_requests=model_b,
            model_a_percentage=round(model_a_pct, 2),
            model_b_percentage=round(model_b_pct, 2),
            current_config=config,
        )

    @bentoml.api(route="/health")
    async def health(self) -> HealthResponse:
        """
        健康检查端点

        用于Kubernetes存活探针和就绪探针。
        """
        model_a_loaded = False
        model_b_loaded = False

        try:
            bentoml.tensorflow.get("mnist_model_a:latest")
            model_a_loaded = True
        except bentoml.exceptions.NotFound:
            pass

        try:
            bentoml.tensorflow.get("mnist_model_b:latest")
            model_b_loaded = True
        except bentoml.exceptions.NotFound:
            pass

        status = "healthy" if (model_a_loaded and model_b_loaded) else "degraded"

        return HealthResponse(
            status=status,
            model_a_loaded=model_a_loaded,
            model_b_loaded=model_b_loaded,
            timestamp=time.time(),
        )

    @bentoml.on_startup
    def on_startup(self, ctx: ServiceContext) -> None:
        """服务启动钩子"""
        log_structured(
            logging.INFO,
            "Service starting up",
            config=self._config.to_dict(),
        )

        ab_model_weight.labels(model="model_a").set(self._config.weight_a)
        ab_model_weight.labels(model="model_b").set(self._config.weight_b)

    @bentoml.on_shutdown
    def on_shutdown(self, ctx: ServiceContext) -> None:
        """服务关闭钩子"""
        log_structured(
            logging.INFO,
            "Service shutting down",
            total_requests=self._total_requests,
            model_a_requests=self._model_a_requests,
            model_b_requests=self._model_b_requests,
        )
