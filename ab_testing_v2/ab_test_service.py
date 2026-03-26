"""
TensorFlow 多模型 A/B 测试服务
实现完整的A/B测试系统，包括四种分流策略、动态配置热更新、Prometheus指标监控
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from enum import Enum
from typing import Any, Protocol

import numpy as np
import prometheus_client
import pydantic
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, Field, field_validator, model_validator

import bentoml
from bentoml.io import JSON


logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format='{"timestamp": "%(asctime)s", "level": "%(levelname)s", "message": %(message)s}',
)
logger = logging.getLogger(__name__)


request_total = Counter(
    "ab_request_total",
    "Total A/B test requests",
    ["model", "strategy", "status"],
)

inference_latency = Histogram(
    "ab_inference_latency_seconds",
    "Inference latency in seconds",
    ["model"],
    buckets=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
)

prediction_confidence = Histogram(
    "ab_prediction_confidence",
    "Prediction confidence distribution",
    ["model"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0],
)

model_weight_gauge = Gauge(
    "ab_model_weight",
    "Current model weight percentage",
    ["model"],
)

config_update_total = Counter(
    "ab_config_update_total",
    "Total configuration updates",
)

error_total = Counter(
    "ab_error_total",
    "Total errors",
    ["error_type"],
)

timeout_total = Counter(
    "ab_timeout_total",
    "Total inference timeouts",
    ["model"],
)

model_ready_gauge = Gauge(
    "ab_model_ready",
    "Model ready status (1=ready, 0=not ready)",
    ["model"],
)


class StrategyType(str, Enum):
    WEIGHTED_RANDOM = "weighted_random"
    FEATURE_HASH = "feature_hash"
    TIME_WINDOW = "time_window"
    FULL_SWITCH = "full_switch"


class ABConfig(BaseModel):
    strategy: StrategyType = StrategyType.WEIGHTED_RANDOM
    model_a_weight: float = Field(default=50.0, ge=0.0, le=100.0)
    model_b_weight: float = Field(default=50.0, ge=0.0, le=100.0)
    active_model: str = Field(default="model_a")
    window_seconds: int = Field(default=600, ge=60)
    timeout_seconds: float = Field(default=5.0, ge=0.1)

    @model_validator(mode="after")
    def validate_weights(self) -> "ABConfig":
        if self.strategy == StrategyType.WEIGHTED_RANDOM:
            total = self.model_a_weight + self.model_b_weight
            if abs(total - 100.0) > 0.01:
                raise ValueError(f"Weights must sum to 100%, got {total}%")
        return self

    @model_validator(mode="after")
    def validate_active_model(self) -> "ABConfig":
        if self.strategy == StrategyType.FULL_SWITCH:
            if self.active_model not in ["model_a", "model_b"]:
                raise ValueError(f"active_model must be 'model_a' or 'model_b', got {self.active_model}")
        return self


class PredictRequest(BaseModel):
    data: list[list[float]] = Field(..., description="Input data for prediction")
    user_id: str | None = Field(default=None, description="Optional user ID for feature hash routing")

    @field_validator("data")
    @classmethod
    def validate_data(cls, v: list[list[float]]) -> list[list[float]]:
        arr = np.array(v)
        if arr.ndim not in [2, 3]:
            raise ValueError(f"Data must be 2D or 3D, got {arr.ndim}D")
        if arr.ndim == 2:
            if arr.shape[1] not in [784, 28]:
                raise ValueError(f"2D data must have shape (batch, 784) or (batch, 28), got {arr.shape}")
        elif arr.ndim == 3:
            if arr.shape[1] != 28 or arr.shape[2] not in [1, 28]:
                raise ValueError(f"3D data must have shape (batch, 28, 28) or (batch, 28, 1), got {arr.shape}")
        if arr.min() < 0 or arr.max() > 255:
            raise ValueError(f"Pixel values must be in [0, 255], got range [{arr.min()}, {arr.max()}]")
        return v


class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    model_used: str
    strategy: str
    latency_ms: float
    request_id: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    models: dict[str, dict[str, Any]]
    config: dict[str, Any]
    timestamp: str


class MetricsResponse(BaseModel):
    request_counts: dict[str, int]
    avg_latency_ms: dict[str, float]
    model_weights: dict[str, float]
    config_updates: int
    errors: dict[str, int]


class RoutingStrategy(Protocol):
    def select_model(self, config: ABConfig, user_id: str | None) -> str: ...


class WeightedRandomStrategy:
    def select_model(self, config: ABConfig, user_id: str | None) -> str:
        rand = np.random.random() * 100
        return "model_a" if rand < config.model_a_weight else "model_b"


class FeatureHashStrategy:
    def select_model(self, config: ABConfig, user_id: str | None) -> str:
        if user_id is None:
            return WeightedRandomStrategy().select_model(config, user_id)
        hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
        return "model_a" if (hash_value % 100) < config.model_a_weight else "model_b"


class TimeWindowStrategy:
    def __init__(self) -> None:
        self._start_time = time.time()

    def select_model(self, config: ABConfig, user_id: str | None) -> str:
        elapsed = time.time() - self._start_time
        window_index = int(elapsed / config.window_seconds)
        return "model_a" if window_index % 2 == 0 else "model_b"


class FullSwitchStrategy:
    def select_model(self, config: ABConfig, user_id: str | None) -> str:
        return config.active_model


STRATEGIES: dict[StrategyType, RoutingStrategy] = {
    StrategyType.WEIGHTED_RANDOM: WeightedRandomStrategy(),
    StrategyType.FEATURE_HASH: FeatureHashStrategy(),
    StrategyType.TIME_WINDOW: TimeWindowStrategy(),
    StrategyType.FULL_SWITCH: FullSwitchStrategy(),
}


class ABConfigManager:
    def __init__(self, initial_config: ABConfig | None = None) -> None:
        self._config = initial_config or ABConfig()
        self._config_history: list[ABConfig] = []
        self._lock = threading.RLock()
        self._update_count = 0

    def get_config(self) -> ABConfig:
        with self._lock:
            return self._config.model_copy()

    def update_config(self, new_config: ABConfig) -> None:
        with self._lock:
            self._config_history.append(self._config.model_copy())
            if len(self._config_history) > 10:
                self._config_history.pop(0)
            self._config = new_config
            self._update_count += 1
            config_update_total.inc()
            model_weight_gauge.labels(model="model_a").set(new_config.model_a_weight)
            model_weight_gauge.labels(model="model_b").set(new_config.model_b_weight)

    def rollback(self) -> ABConfig | None:
        with self._lock:
            if not self._config_history:
                return None
            self._config = self._config_history.pop()
            model_weight_gauge.labels(model="model_a").set(self._config.model_a_weight)
            model_weight_gauge.labels(model="model_b").set(self._config.model_b_weight)
            return self._config.model_copy()

    def get_update_count(self) -> int:
        with self._lock:
            return self._update_count


config_manager = ABConfigManager()


class ModelManager:
    def __init__(self) -> None:
        self._models: dict[str, bentoml.Model] = {}
        self._runners: dict[str, Any] = {}
        self._ready: dict[str, bool] = {}
        self._lock = threading.Lock()

    def load_models(self) -> None:
        with self._lock:
            try:
                model_a = bentoml.tensorflow.get("mnist_speed_model:latest")
                self._models["model_a"] = model_a
                self._runners["model_a"] = model_a.to_runner()
                self._ready["model_a"] = True
                model_ready_gauge.labels(model="model_a").set(1)
                logger.info(f"Loaded model_a: {model_a.tag}")
            except Exception as e:
                self._ready["model_a"] = False
                model_ready_gauge.labels(model="model_a").set(0)
                error_total.labels(error_type="model_error").inc()
                logger.error(f"Failed to load model_a: {e}")

            try:
                model_b = bentoml.tensorflow.get("mnist_accuracy_model:latest")
                self._models["model_b"] = model_b
                self._runners["model_b"] = model_b.to_runner()
                self._ready["model_b"] = True
                model_ready_gauge.labels(model="model_b").set(1)
                logger.info(f"Loaded model_b: {model_b.tag}")
            except Exception as e:
                self._ready["model_b"] = False
                model_ready_gauge.labels(model="model_b").set(0)
                error_total.labels(error_type="model_error").inc()
                logger.error(f"Failed to load model_b: {e}")

    def is_ready(self, model_name: str) -> bool:
        return self._ready.get(model_name, False)

    def all_ready(self) -> bool:
        return all(self._ready.values())

    def get_model(self, model_name: str) -> bentoml.Model | None:
        return self._models.get(model_name)

    def get_runner(self, model_name: str) -> Any:
        return self._runners.get(model_name)

    def get_metadata(self, model_name: str) -> dict[str, Any]:
        model = self._models.get(model_name)
        if model:
            return model.info.metadata or {}
        return {}


model_manager = ModelManager()


def preprocess_input(data: list[list[float]]) -> np.ndarray:
    arr = np.array(data, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == 784:
            arr = arr.reshape(-1, 28, 28, 1)
        elif arr.shape[1] == 28:
            arr = arr.reshape(-1, 28, 28, 1)
    elif arr.ndim == 3:
        arr = arr.reshape(-1, 28, 28, 1)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def generate_request_id() -> str:
    return f"req-{uuid.uuid4().hex[:12]}"


def log_request(
    request_id: str,
    user_id: str | None,
    model_selected: str,
    strategy: str,
    latency_ms: float,
    confidence: float,
    prediction: int,
    actual_model_latency: float,
    input_shape: tuple[int, ...],
) -> None:
    log_data = {
        "request_id": request_id,
        "user_id": user_id,
        "model_selected": model_selected,
        "strategy": strategy,
        "latency_ms": round(latency_ms, 2),
        "confidence": round(confidence, 4),
        "prediction": prediction,
        "actual_model_latency": round(actual_model_latency, 2),
        "input_shape": list(input_shape),
    }
    logger.info(json.dumps(log_data))


def log_error(request_id: str, error_type: str, error_message: str, exc: Exception | None = None) -> None:
    error_total.labels(error_type=error_type).inc()
    log_data = {
        "request_id": request_id,
        "error_type": error_type,
        "error_message": error_message,
        "stack_trace": traceback.format_exc() if exc else None,
    }
    logger.error(json.dumps(log_data))


model_a_runner = bentoml.tensorflow.get("mnist_speed_model:latest").to_runner()
model_b_runner = bentoml.tensorflow.get("mnist_accuracy_model:latest").to_runner()


@bentoml.service(
    name="tensorflow_ab_test_service",
    resources={"cpu": "2"},
    traffic={"timeout": 30},
)
class ABTestService:
    def __init__(self) -> None:
        self._initialized = False
        self._init_lock = threading.Lock()
        self._request_counts: dict[str, int] = {"model_a": 0, "model_b": 0}
        self._latency_sums: dict[str, float] = {"model_a": 0.0, "model_b": 0.0}
        self._error_counts: dict[str, int] = {
            "validation_error": 0,
            "model_error": 0,
            "config_error": 0,
        }

    @bentoml.on_startup
    def startup(self) -> None:
        with self._init_lock:
            if not self._initialized:
                model_manager.load_models()
                config = config_manager.get_config()
                model_weight_gauge.labels(model="model_a").set(config.model_a_weight)
                model_weight_gauge.labels(model="model_b").set(config.model_b_weight)
                self._initialized = True
                logger.info("ABTestService initialized successfully")

    def _run_inference(self, model_name: str, input_data: np.ndarray) -> tuple[np.ndarray, float]:
        start_time = time.perf_counter()
        if model_name == "model_a":
            runner = model_a_runner
        else:
            runner = model_b_runner
        result = runner.predict.run(input_data)
        latency = time.perf_counter() - start_time
        return result, latency

    def _select_model(self, config: ABConfig, user_id: str | None) -> str:
        strategy = STRATEGIES.get(config.strategy)
        if strategy is None:
            raise ValueError(f"Unknown strategy: {config.strategy}")
        return strategy.select_model(config, user_id)

    def _update_metrics(self, model_name: str, latency: float) -> None:
        self._request_counts[model_name] += 1
        self._latency_sums[model_name] += latency

    @bentoml.api(route="/predict")
    async def predict(self, request: PredictRequest) -> PredictResponse:
        request_id = generate_request_id()
        start_time = time.perf_counter()

        try:
            config = config_manager.get_config()
            model_name = self._select_model(config, request.user_id)

            if not model_manager.is_ready(model_name):
                log_error(request_id, "model_error", f"Model {model_name} is not ready")
                raise bentoml.exceptions.ServiceUnavailable(f"Model {model_name} is not ready")

            input_data = preprocess_input(request.data)
            predictions, model_latency = self._run_inference(model_name, input_data)

            predicted_class = int(np.argmax(predictions[0]))
            confidence = float(np.max(predictions[0]))

            inference_latency.labels(model=model_name).observe(model_latency)
            prediction_confidence.labels(model=model_name).observe(confidence)
            request_total.labels(model=model_name, strategy=config.strategy.value, status="success").inc()

            self._update_metrics(model_name, model_latency)

            total_latency = (time.perf_counter() - start_time) * 1000

            log_request(
                request_id=request_id,
                user_id=request.user_id,
                model_selected=model_name,
                strategy=config.strategy.value,
                latency_ms=total_latency,
                confidence=confidence,
                prediction=predicted_class,
                actual_model_latency=model_latency * 1000,
                input_shape=input_data.shape,
            )

            return PredictResponse(
                prediction=predicted_class,
                confidence=confidence,
                model_used=model_name,
                strategy=config.strategy.value,
                latency_ms=total_latency,
                request_id=request_id,
            )

        except pydantic.ValidationError as e:
            log_error(request_id, "validation_error", str(e), e)
            request_total.labels(model="unknown", strategy="unknown", status="error").inc()
            raise bentoml.exceptions.BadInput(f"Validation error: {e}")
        except bentoml.exceptions.BentoMLException:
            raise
        except Exception as e:
            log_error(request_id, "model_error", str(e), e)
            request_total.labels(model="unknown", strategy="unknown", status="error").inc()
            raise bentoml.exceptions.InternalServerError(f"Internal error: {e}")

    @bentoml.api(route="/predict/model_a")
    async def predict_model_a(self, request: PredictRequest) -> PredictResponse:
        request_id = generate_request_id()
        start_time = time.perf_counter()

        try:
            if not model_manager.is_ready("model_a"):
                log_error(request_id, "model_error", "Model A is not ready")
                raise bentoml.exceptions.ServiceUnavailable("Model A is not ready")

            input_data = preprocess_input(request.data)
            predictions, model_latency = self._run_inference("model_a", input_data)

            predicted_class = int(np.argmax(predictions[0]))
            confidence = float(np.max(predictions[0]))

            inference_latency.labels(model="model_a").observe(model_latency)
            prediction_confidence.labels(model="model_a").observe(confidence)
            request_total.labels(model="model_a", strategy="forced", status="success").inc()

            self._update_metrics("model_a", model_latency)

            total_latency = (time.perf_counter() - start_time) * 1000

            log_request(
                request_id=request_id,
                user_id=request.user_id,
                model_selected="model_a",
                strategy="forced",
                latency_ms=total_latency,
                confidence=confidence,
                prediction=predicted_class,
                actual_model_latency=model_latency * 1000,
                input_shape=input_data.shape,
            )

            return PredictResponse(
                prediction=predicted_class,
                confidence=confidence,
                model_used="model_a",
                strategy="forced",
                latency_ms=total_latency,
                request_id=request_id,
            )

        except pydantic.ValidationError as e:
            log_error(request_id, "validation_error", str(e), e)
            raise bentoml.exceptions.BadInput(f"Validation error: {e}")
        except bentoml.exceptions.BentoMLException:
            raise
        except Exception as e:
            log_error(request_id, "model_error", str(e), e)
            raise bentoml.exceptions.InternalServerError(f"Internal error: {e}")

    @bentoml.api(route="/predict/model_b")
    async def predict_model_b(self, request: PredictRequest) -> PredictResponse:
        request_id = generate_request_id()
        start_time = time.perf_counter()

        try:
            if not model_manager.is_ready("model_b"):
                log_error(request_id, "model_error", "Model B is not ready")
                raise bentoml.exceptions.ServiceUnavailable("Model B is not ready")

            input_data = preprocess_input(request.data)
            predictions, model_latency = self._run_inference("model_b", input_data)

            predicted_class = int(np.argmax(predictions[0]))
            confidence = float(np.max(predictions[0]))

            inference_latency.labels(model="model_b").observe(model_latency)
            prediction_confidence.labels(model="model_b").observe(confidence)
            request_total.labels(model="model_b", strategy="forced", status="success").inc()

            self._update_metrics("model_b", model_latency)

            total_latency = (time.perf_counter() - start_time) * 1000

            log_request(
                request_id=request_id,
                user_id=request.user_id,
                model_selected="model_b",
                strategy="forced",
                latency_ms=total_latency,
                confidence=confidence,
                prediction=predicted_class,
                actual_model_latency=model_latency * 1000,
                input_shape=input_data.shape,
            )

            return PredictResponse(
                prediction=predicted_class,
                confidence=confidence,
                model_used="model_b",
                strategy="forced",
                latency_ms=total_latency,
                request_id=request_id,
            )

        except pydantic.ValidationError as e:
            log_error(request_id, "validation_error", str(e), e)
            raise bentoml.exceptions.BadInput(f"Validation error: {e}")
        except bentoml.exceptions.BentoMLException:
            raise
        except Exception as e:
            log_error(request_id, "model_error", str(e), e)
            raise bentoml.exceptions.InternalServerError(f"Internal error: {e}")

    @bentoml.api(route="/ab/config", method="GET")
    async def get_config(self) -> dict[str, Any]:
        config = config_manager.get_config()
        return {
            "strategy": config.strategy.value,
            "model_a_weight": config.model_a_weight,
            "model_b_weight": config.model_b_weight,
            "active_model": config.active_model,
            "window_seconds": config.window_seconds,
            "timeout_seconds": config.timeout_seconds,
        }

    @bentoml.api(route="/ab/config", method="PUT")
    async def update_config(self, config: ABConfig) -> dict[str, Any]:
        try:
            config_manager.update_config(config)
            logger.info(f"Configuration updated: {config.model_dump()}")
            return {
                "status": "success",
                "message": "Configuration updated successfully",
                "config": config.model_dump(),
            }
        except pydantic.ValidationError as e:
            error_total.labels(error_type="config_error").inc()
            raise bentoml.exceptions.BadInput(f"Configuration validation error: {e}")
        except ValueError as e:
            error_total.labels(error_type="config_error").inc()
            raise bentoml.exceptions.InternalServerError(f"Configuration error: {e}")

    @bentoml.api(route="/ab/metrics", method="GET")
    async def get_metrics(self) -> MetricsResponse:
        avg_latency = {}
        for model in ["model_a", "model_b"]:
            if self._request_counts[model] > 0:
                avg_latency[model] = (self._latency_sums[model] / self._request_counts[model]) * 1000
            else:
                avg_latency[model] = 0.0

        config = config_manager.get_config()

        return MetricsResponse(
            request_counts=self._request_counts.copy(),
            avg_latency_ms=avg_latency,
            model_weights={
                "model_a": config.model_a_weight,
                "model_b": config.model_b_weight,
            },
            config_updates=config_manager.get_update_count(),
            errors=self._error_counts.copy(),
        )

    @bentoml.api(route="/ab/rollback", method="POST")
    async def rollback_config(self) -> dict[str, Any]:
        previous_config = config_manager.rollback()
        if previous_config is None:
            raise bentoml.exceptions.BadInput("No previous configuration to rollback to")

        logger.info(f"Configuration rolled back to: {previous_config.model_dump()}")
        return {
            "status": "success",
            "message": "Configuration rolled back successfully",
            "config": previous_config.model_dump(),
        }

    @bentoml.api(route="/health", method="GET")
    async def health(self) -> HealthResponse:
        models_status = {}
        for model_name in ["model_a", "model_b"]:
            is_ready = model_manager.is_ready(model_name)
            metadata = model_manager.get_metadata(model_name)
            models_status[model_name] = {
                "loaded": is_ready,
                "latency_ms": metadata.get("inference_latency_ms", 0),
                "accuracy": metadata.get("accuracy", 0),
                "parameter_count": metadata.get("parameter_count", 0),
            }

        config = config_manager.get_config()

        all_ready = model_manager.all_ready()
        status = "healthy" if all_ready else "degraded"

        return HealthResponse(
            status=status,
            models=models_status,
            config=config.model_dump(),
            timestamp=datetime.utcnow().isoformat(),
        )

    @bentoml.api(route="/health/ready", method="GET")
    async def health_ready(self) -> dict[str, Any]:
        if not model_manager.all_ready():
            raise bentoml.exceptions.ServiceUnavailable("Service not ready")
        return {"status": "ready"}

    @bentoml.api(route="/health/live", method="GET")
    async def health_live(self) -> dict[str, str]:
        return {"status": "alive"}
