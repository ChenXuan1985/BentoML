"""
TensorFlow A/B Testing Service with BentoML

Production-ready multi-model A/B testing system with:
- 4 routing strategies
- Prometheus metrics
- Dynamic configuration
- Comprehensive health checks
"""

from __future__ import annotations

import os
import json
import time
import hashlib
import logging
import threading
from datetime import datetime
from typing import Literal, Any
from contextvars import ContextVar

import numpy as np
import tensorflow as tf
from pydantic import BaseModel, Field, field_validator, model_validator
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

import bentoml
from bentoml.io import JSON


# Configure structured logging
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "request_id"):
            log_data["request_id"] = record.request_id
        if hasattr(record, "user_id"):
            log_data["user_id"] = record.user_id
        if hasattr(record, "model_selected"):
            log_data["model_selected"] = record.model_selected
        if hasattr(record, "strategy"):
            log_data["strategy"] = record.strategy
        if hasattr(record, "latency_ms"):
            log_data["latency_ms"] = record.latency_ms
        if hasattr(record, "confidence"):
            log_data["confidence"] = record.confidence
        if hasattr(record, "prediction"):
            log_data["prediction"] = record.prediction
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


logger = logging.getLogger("ab_test_service")
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)
log_level = os.getenv("LOG_LEVEL", "INFO")
logger.setLevel(getattr(logging, log_level))


# Prometheus Metrics (8 metrics as required)
REQUESTS_TOTAL = Counter(
    "ab_requests_total",
    "Total number of requests",
    ["model", "strategy", "status"]
)

INFERENCE_LATENCY = Histogram(
    "ab_inference_latency_seconds",
    "Inference latency in seconds",
    ["model"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

PREDICTION_CONFIDENCE = Histogram(
    "ab_prediction_confidence",
    "Prediction confidence distribution",
    ["model"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
)

CURRENT_WEIGHT = Gauge(
    "ab_current_weight",
    "Current traffic weight for each model",
    ["model"]
)

CONFIG_UPDATES = Counter(
    "ab_config_updates_total",
    "Total number of configuration updates"
)

ERRORS_TOTAL = Counter(
    "ab_errors_total",
    "Total number of errors",
    ["error_type"]
)

TIMEOUTS_TOTAL = Counter(
    "ab_timeouts_total",
    "Total number of inference timeouts"
)

MODEL_WARMUP_STATUS = Gauge(
    "ab_model_warmup_status",
    "Model warmup completion status (1=ready, 0=not ready)",
    ["model"]
)


# Context variables for request tracking
request_id_var: ContextVar[str] = ContextVar("request_id", default="")
user_id_var: ContextVar[str] = ContextVar("user_id", default="")


# Configuration Models
class ABConfig(BaseModel):
    """A/B Testing Configuration"""
    strategy: Literal["weighted_random", "feature_routing", "time_window", "full_switch"] = "weighted_random"
    model_a_weight: int = Field(default=50, ge=0, le=100)
    model_b_weight: int = Field(default=50, ge=0, le=100)
    time_window_minutes: int = Field(default=10, ge=1)
    full_switch_model: Literal["A", "B"] = "A"
    feature_routing_key: str = "user_id"
    
    @model_validator(mode="after")
    def validate_weight_sum(self):
        if self.strategy == "weighted_random":
            if self.model_a_weight + self.model_b_weight != 100:
                raise ValueError("Model weights must sum to 100")
        return self


class PredictRequest(BaseModel):
    """Prediction request with flexible input format"""
    data: list[list[float]] | list[list[list[list[float]]]]
    user_id: str = Field(default="anonymous")
    
    @field_validator("data")
    @classmethod
    def validate_data(cls, v):
        if not v:
            raise ValueError("Data cannot be empty")
        arr = np.array(v)
        if arr.ndim not in [2, 4]:
            raise ValueError("Input must be 2D (batch, 784) or 4D (batch, 28, 28, 1)")
        if arr.ndim == 2 and arr.shape[1] != 784:
            raise ValueError("2D input must have shape (batch, 784)")
        if arr.ndim == 4 and (arr.shape[1] != 28 or arr.shape[2] != 28 or arr.shape[3] != 1):
            raise ValueError("4D input must have shape (batch, 28, 28, 1)")
        
        # Validate pixel range
        if arr.min() < 0 or arr.max() > 255:
            raise ValueError("Pixel values must be in range [0, 255]")
        
        return v


class PredictResponse(BaseModel):
    """Prediction response"""
    predictions: list[int]
    confidences: list[float]
    model_used: str
    strategy: str
    latency_ms: float
    request_id: str


class ConfigUpdateRequest(BaseModel):
    """Configuration update request"""
    strategy: Literal["weighted_random", "feature_routing", "time_window", "full_switch"] | None = None
    model_a_weight: int | None = Field(default=None, ge=0, le=100)
    model_b_weight: int | None = Field(default=None, ge=0, le=100)
    time_window_minutes: int | None = Field(default=None, ge=1)
    full_switch_model: Literal["A", "B"] | None = None


class ABTestMetrics(BaseModel):
    """A/B Test metrics response"""
    total_requests: dict[str, int]
    average_latency_ms: dict[str, float]
    error_rate: dict[str, float]
    current_config: dict[str, Any]


# Thread-safe configuration manager
class ConfigManager:
    """Thread-safe configuration manager with history"""
    
    def __init__(self):
        self._lock = threading.RLock()
        self._config = ABConfig()
        self._history: list[tuple[datetime, ABConfig]] = []
        self._save_config_to_history()
    
    def get_config(self) -> ABConfig:
        with self._lock:
            return self._config.model_copy()
    
    def update_config(self, update: ConfigUpdateRequest) -> ABConfig:
        with self._lock:
            current = self._config.model_copy()
            
            if update.strategy is not None:
                current.strategy = update.strategy
            if update.model_a_weight is not None:
                current.model_a_weight = update.model_a_weight
            if update.model_b_weight is not None:
                current.model_b_weight = update.model_b_weight
            if update.time_window_minutes is not None:
                current.time_window_minutes = update.time_window_minutes
            if update.full_switch_model is not None:
                current.full_switch_model = update.full_switch_model
            
            # Validate
            if current.strategy == "weighted_random":
                if current.model_a_weight + current.model_b_weight != 100:
                    raise ValueError("Model weights must sum to 100")
            
            self._config = current
            self._save_config_to_history()
            CONFIG_UPDATES.inc()
            
            # Update Prometheus gauge
            CURRENT_WEIGHT.labels(model="A").set(self._config.model_a_weight)
            CURRENT_WEIGHT.labels(model="B").set(self._config.model_b_weight)
            
            return self._config
    
    def rollback(self) -> ABConfig:
        """Rollback to previous configuration"""
        with self._lock:
            if len(self._history) < 2:
                raise ValueError("No previous configuration to rollback")
            self._history.pop()  # Remove current
            _, previous = self._history[-1]
            self._config = previous
            
            CURRENT_WEIGHT.labels(model="A").set(self._config.model_a_weight)
            CURRENT_WEIGHT.labels(model="B").set(self._config.model_b_weight)
            
            return self._config
    
    def _save_config_to_history(self):
        self._history.append((datetime.utcnow(), self._config.model_copy()))


# Initialize config manager
config_manager = ConfigManager()


# BentoML Service Definition
@bentoml.service(
    name="ab_test_service",
    image=bentoml.images.Image(python_version="3.11")
    .python_packages(
        "tensorflow==2.15.0",
        "prometheus-client>=0.10.0",
        "numpy",
        "pydantic>=2.0.0"
    )
)
class ABTestService:
    """A/B Testing Service for TensorFlow Models"""
    
    def __init__(self):
        self.model_a = None
        self.model_b = None
        self.model_a_ready = False
        self.model_b_ready = False
        self.request_count = {"A": 0, "B": 0}
        self.error_count = {"A": 0, "B": 0}
        self.latency_sum = {"A": 0.0, "B": 0.0}
        
        self._load_models()
        self._warmup_models()
    
    def _load_models(self):
        """Load models from BentoML model store"""
        try:
            self.model_a = bentoml.tensorflow.load_model("mnist_speed_model:latest")
            logger.info("Model A (speed) loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Model A: {e}")
            ERRORS_TOTAL.labels(error_type="model_error").inc()
        
        try:
            self.model_b = bentoml.tensorflow.load_model("mnist_accuracy_model:latest")
            logger.info("Model B (accuracy) loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Model B: {e}")
            ERRORS_TOTAL.labels(error_type="model_error").inc()
    
    def _warmup_models(self):
        """Warmup models with dummy data"""
        dummy_data = np.zeros((1, 28, 28, 1), dtype=np.float32)
        
        if self.model_a is not None:
            try:
                _ = self.model_a(dummy_data, training=False)
                self.model_a_ready = True
                MODEL_WARMUP_STATUS.labels(model="A").set(1)
                logger.info("Model A warmup complete")
            except Exception as e:
                logger.error(f"Model A warmup failed: {e}")
                MODEL_WARMUP_STATUS.labels(model="A").set(0)
        
        if self.model_b is not None:
            try:
                _ = self.model_b(dummy_data, training=False)
                self.model_b_ready = True
                MODEL_WARMUP_STATUS.labels(model="B").set(1)
                logger.info("Model B warmup complete")
            except Exception as e:
                logger.error(f"Model B warmup failed: {e}")
                MODEL_WARMUP_STATUS.labels(model="B").set(0)
    
    def _select_model(self, user_id: str) -> tuple[str, tf.keras.Model]:
        """Select model based on A/B strategy"""
        config = config_manager.get_config()
        
        if config.strategy == "full_switch":
            if config.full_switch_model == "A":
                return "A", self.model_a
            else:
                return "B", self.model_b
        
        elif config.strategy == "time_window":
            current_minute = datetime.utcnow().minute
            window = config.time_window_minutes
            if (current_minute // window) % 2 == 0:
                return "A", self.model_a
            else:
                return "B", self.model_b
        
        elif config.strategy == "feature_routing":
            hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
            if hash_value % 2 == 0:
                return "A", self.model_a
            else:
                return "B", self.model_b
        
        else:  # weighted_random
            import random
            if random.randint(1, 100) <= config.model_a_weight:
                return "A", self.model_a
            else:
                return "B", self.model_b
    
    def _preprocess_data(self, data: list) -> np.ndarray:
        """Preprocess input data to correct format"""
        arr = np.array(data, dtype=np.float32)
        
        if arr.ndim == 2:
            # (batch, 784) -> (batch, 28, 28, 1)
            arr = arr.reshape(-1, 28, 28, 1)
        
        # Normalize if needed
        if arr.max() > 1.0:
            arr = arr / 255.0
        
        return arr
    
    @bentoml.api(route="/predict")
    def predict(self, request: PredictRequest) -> PredictResponse:
        """A/B test prediction endpoint"""
        request_id = hashlib.md5(f"{time.time()}{request.user_id}".encode()).hexdigest()[:16]
        request_id_var.set(request_id)
        user_id_var.set(request.user_id)
        
        extra = {
            "request_id": request_id,
            "user_id": request.user_id
        }
        
        try:
            # Select model
            model_name, model = self._select_model(request.user_id)
            extra["model_selected"] = model_name
            extra["strategy"] = config_manager.get_config().strategy
            
            if model is None or (model_name == "A" and not self.model_a_ready) or (model_name == "B" and not self.model_b_ready):
                ERRORS_TOTAL.labels(error_type="model_error").inc()
                REQUESTS_TOTAL.labels(model=model_name, strategy=config_manager.get_config().strategy, status="error").inc()
                raise bentoml.exceptions.ServiceUnavailable("Model not ready")
            
            # Preprocess
            input_data = self._preprocess_data(request.data)
            
            # Inference
            start_time = time.perf_counter()
            predictions = model(input_data, training=False)
            latency = time.perf_counter() - start_time
            latency_ms = latency * 1000
            
            # Process results
            pred_probs = predictions.numpy()
            pred_labels = np.argmax(pred_probs, axis=1).tolist()
            confidences = np.max(pred_probs, axis=1).tolist()
            
            # Update metrics
            INFERENCE_LATENCY.labels(model=model_name).observe(latency)
            for conf in confidences:
                PREDICTION_CONFIDENCE.labels(model=model_name).observe(conf)
            REQUESTS_TOTAL.labels(model=model_name, strategy=config_manager.get_config().strategy, status="success").inc()
            
            # Update internal stats
            self.request_count[model_name] += 1
            self.latency_sum[model_name] += latency_ms
            
            # Log
            extra["latency_ms"] = latency_ms
            extra["confidence"] = confidences[0] if confidences else 0
            extra["prediction"] = pred_labels[0] if pred_labels else -1
            logger.info("Prediction completed", extra=extra)
            
            return PredictResponse(
                predictions=pred_labels,
                confidences=confidences,
                model_used=model_name,
                strategy=config_manager.get_config().strategy,
                latency_ms=latency_ms,
                request_id=request_id
            )
            
        except Exception as e:
            ERRORS_TOTAL.labels(error_type="model_error").inc()
            self.error_count[model_name] += 1
            extra["error"] = str(e)
            logger.error(f"Prediction failed: {e}", extra=extra, exc_info=True)
            raise
    
    @bentoml.api(route="/predict/model_a")
    def predict_model_a(self, request: PredictRequest) -> PredictResponse:
        """Force prediction using Model A"""
        request_id = hashlib.md5(f"{time.time()}{request.user_id}".encode()).hexdigest()[:16]
        
        if not self.model_a_ready or self.model_a is None:
            raise bentoml.exceptions.ServiceUnavailable("Model A not ready")
        
        input_data = self._preprocess_data(request.data)
        
        start_time = time.perf_counter()
        predictions = self.model_a(input_data, training=False)
        latency = time.perf_counter() - start_time
        latency_ms = latency * 1000
        
        pred_probs = predictions.numpy()
        pred_labels = np.argmax(pred_probs, axis=1).tolist()
        confidences = np.max(pred_probs, axis=1).tolist()
        
        INFERENCE_LATENCY.labels(model="A").observe(latency)
        for conf in confidences:
            PREDICTION_CONFIDENCE.labels(model="A").observe(conf)
        REQUESTS_TOTAL.labels(model="A", strategy="forced", status="success").inc()
        
        self.request_count["A"] += 1
        self.latency_sum["A"] += latency_ms
        
        return PredictResponse(
            predictions=pred_labels,
            confidences=confidences,
            model_used="A",
            strategy="forced",
            latency_ms=latency_ms,
            request_id=request_id
        )
    
    @bentoml.api(route="/predict/model_b")
    def predict_model_b(self, request: PredictRequest) -> PredictResponse:
        """Force prediction using Model B"""
        request_id = hashlib.md5(f"{time.time()}{request.user_id}".encode()).hexdigest()[:16]
        
        if not self.model_b_ready or self.model_b is None:
            raise bentoml.exceptions.ServiceUnavailable("Model B not ready")
        
        input_data = self._preprocess_data(request.data)
        
        start_time = time.perf_counter()
        predictions = self.model_b(input_data, training=False)
        latency = time.perf_counter() - start_time
        latency_ms = latency * 1000
        
        pred_probs = predictions.numpy()
        pred_labels = np.argmax(pred_probs, axis=1).tolist()
        confidences = np.max(pred_probs, axis=1).tolist()
        
        INFERENCE_LATENCY.labels(model="B").observe(latency)
        for conf in confidences:
            PREDICTION_CONFIDENCE.labels(model="B").observe(conf)
        REQUESTS_TOTAL.labels(model="B", strategy="forced", status="success").inc()
        
        self.request_count["B"] += 1
        self.latency_sum["B"] += latency_ms
        
        return PredictResponse(
            predictions=pred_labels,
            confidences=confidences,
            model_used="B",
            strategy="forced",
            latency_ms=latency_ms,
            request_id=request_id
        )
    
    @bentoml.api(route="/ab/config", output=JSON())
    def get_config(self) -> dict:
        """Get current A/B configuration"""
        config = config_manager.get_config()
        return {
            "strategy": config.strategy,
            "model_a_weight": config.model_a_weight,
            "model_b_weight": config.model_b_weight,
            "time_window_minutes": config.time_window_minutes,
            "full_switch_model": config.full_switch_model,
            "feature_routing_key": config.feature_routing_key
        }
    
    @bentoml.api(route="/ab/config/update", input=JSON(), output=JSON())
    def update_config(self, request: dict) -> dict:
        """Update A/B configuration"""
        try:
            update = ConfigUpdateRequest(**request)
            new_config = config_manager.update_config(update)
            logger.info(f"Configuration updated: {new_config.strategy}")
            return {
                "status": "success",
                "config": {
                    "strategy": new_config.strategy,
                    "model_a_weight": new_config.model_a_weight,
                    "model_b_weight": new_config.model_b_weight,
                    "time_window_minutes": new_config.time_window_minutes,
                    "full_switch_model": new_config.full_switch_model
                }
            }
        except ValueError as e:
            ERRORS_TOTAL.labels(error_type="validation_error").inc()
            logger.error(f"Config validation error: {e}")
            raise bentoml.exceptions.InvalidArgument(str(e))
        except Exception as e:
            ERRORS_TOTAL.labels(error_type="config_error").inc()
            logger.error(f"Config update error: {e}")
            raise
    
    @bentoml.api(route="/ab/metrics", output=JSON())
    def get_metrics(self) -> dict:
        """Get A/B test metrics"""
        config = config_manager.get_config()
        
        avg_latency_a = self.latency_sum["A"] / self.request_count["A"] if self.request_count["A"] > 0 else 0
        avg_latency_b = self.latency_sum["B"] / self.request_count["B"] if self.request_count["B"] > 0 else 0
        
        error_rate_a = self.error_count["A"] / self.request_count["A"] if self.request_count["A"] > 0 else 0
        error_rate_b = self.error_count["B"] / self.request_count["B"] if self.request_count["B"] > 0 else 0
        
        return {
            "total_requests": self.request_count,
            "error_count": self.error_count,
            "average_latency_ms": {"A": avg_latency_a, "B": avg_latency_b},
            "error_rate": {"A": error_rate_a, "B": error_rate_b},
            "current_config": {
                "strategy": config.strategy,
                "model_a_weight": config.model_a_weight,
                "model_b_weight": config.model_b_weight
            }
        }
    
    @bentoml.api(route="/ab/rollback", output=JSON())
    def rollback_config(self) -> dict:
        """Rollback to previous configuration"""
        try:
            previous_config = config_manager.rollback()
            logger.info("Configuration rolled back")
            return {
                "status": "success",
                "message": "Rolled back to previous configuration",
                "config": {
                    "strategy": previous_config.strategy,
                    "model_a_weight": previous_config.model_a_weight,
                    "model_b_weight": previous_config.model_b_weight
                }
            }
        except ValueError as e:
            ERRORS_TOTAL.labels(error_type="config_error").inc()
            raise bentoml.exceptions.InvalidArgument(str(e))
    
    @bentoml.api(route="/health", output=JSON())
    def health(self) -> dict:
        """Health check endpoint"""
        return {
            "status": "healthy",
            "models": {
                "A": {"ready": self.model_a_ready, "loaded": self.model_a is not None},
                "B": {"ready": self.model_b_ready, "loaded": self.model_b is not None}
            },
            "timestamp": datetime.utcnow().isoformat()
        }
    
    @bentoml.api(route="/health/ready", output=JSON())
    def health_ready(self) -> dict:
        """Readiness probe for Kubernetes"""
        if self.model_a_ready and self.model_b_ready:
            return {"status": "ready"}
        raise bentoml.exceptions.ServiceUnavailable("Models not ready")
    
    @bentoml.api(route="/health/live", output=JSON())
    def health_live(self) -> dict:
        """Liveness probe for Kubernetes"""
        return {"status": "alive"}


# For direct testing
if __name__ == "__main__":
    service = ABTestService()
    print("Service initialized")
    print(f"Model A ready: {service.model_a_ready}")
    print(f"Model B ready: {service.model_b_ready}")