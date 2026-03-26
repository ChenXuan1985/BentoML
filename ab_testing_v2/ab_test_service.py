#!/usr/bin/env python3
"""
TensorFlow多模型A/B测试服务
支持四种分流策略、动态配置热更新、Prometheus监控等功能
"""

import os
import sys
import time
import json
import hashlib
import logging
import threading
import traceback
from typing import Optional, Dict, Any, List, Union
from enum import Enum
from datetime import datetime, timedelta

import numpy as np
import bentoml
from bentoml.io import NumpyNdarray
from pydantic import BaseModel as PydanticBaseModel
from pydantic import BaseModel, Field, validator
from typing import Any
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from starlette.responses import Response
from starlette.requests import Request
from starlette.middleware.base import BaseHTTPMiddleware

# 配置日志
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format='%(asctime)s %(levelname)s %(name)s %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("ab_test_service")

# Pydantic模型定义
class ABConfig(BaseModel):
    """A/B测试配置模型"""
    strategy: str = Field(..., description="分流策略: weighted_random, feature_routing, time_window, full_switch")
    model_a_weight: int = Field(50, ge=0, le=100, description="Model A权重百分比")
    model_b_weight: int = Field(50, ge=0, le=100, description="Model B权重百分比")
    current_model: Optional[str] = Field(None, description="全量切换时的目标模型: model_a, model_b")
    time_window_minutes: int = Field(10, ge=1, description="时间窗口切换间隔(分钟)")
    
    @validator("model_b_weight")
    def check_weights_sum(cls, v, values):
        """验证权重总和为100%"""
        if "model_a_weight" in values:
            total = values["model_a_weight"] + v
            if total != 100:
                raise ValueError(f"权重总和必须为100%, 当前为 {total}%")
        return v
    
    @validator("strategy")
    def check_valid_strategy(cls, v):
        """验证策略类型有效"""
        valid_strategies = ["weighted_random", "feature_routing", "time_window", "full_switch"]
        if v not in valid_strategies:
            raise ValueError(f"无效的分流策略，可选值: {valid_strategies}")
        return v

class PredictRequest(BaseModel):
    """预测请求模型"""
    instances: List[Any]
    user_id: Optional[str] = Field(None, description="用户ID，用于特征路由")
    request_id: Optional[str] = Field(None, description="请求ID")
    
    @validator("instances", pre=True)
    def check_input_shape(cls, v):
        """验证输入形状是否符合要求"""
        if not v:
            raise ValueError("输入数据不能为空")
        
        first_item = v[0]
        
        # 检查是否为 (batch, 784) 格式
        if isinstance(first_item, list) and len(first_item) == 784:
            return v
        
        # 检查是否为 (batch, 28, 28, 1) 格式或 (batch, 28, 28) 格式
        if isinstance(first_item, list) and len(first_item) == 28:
            if isinstance(first_item[0], list) and len(first_item[0]) == 28:
                # 检查像素值类型
                if isinstance(first_item[0][0], (int, float)):
                    # (batch, 28, 28) 格式，添加通道维度
                    return [[[[float(px)] for px in row] for row in img] for img in v]
                elif isinstance(first_item[0][0], list) and len(first_item[0][0]) == 1:
                    # (batch, 28, 28, 1) 格式，确保是float类型
                    return [[[[float(px[0])] if isinstance(px, list) else [float(px)] for px in row] for row in img] for img in v]
        
        raise ValueError(
            "输入格式必须为 (batch, 784) 或 (batch, 28, 28, 1)，"
            f"当前形状检测失败，第一个样本形状不符合要求"
        )
    
    @validator("instances")
    def check_pixel_range(cls, v):
        """验证像素值范围"""
        flat_values = []
        try:
            for img in v:
                if isinstance(img, list) and len(img) > 0:
                    if isinstance(img[0], list) and len(img[0]) > 0 and isinstance(img[0][0], list):
                        # (28, 28, 1) 格式
                        for row in img:
                            for pixel in row:
                                if isinstance(pixel, list) and len(pixel) > 0:
                                    val = float(pixel[0])
                                    flat_values.append(val)
                    else:
                        # (784,) 格式
                        for val in img:
                            flat_values.append(float(val))
        except (ValueError, TypeError) as e:
            raise ValueError(f"像素值必须为数字类型: {e}")
        
        if not flat_values:
            return v
            
        min_val = min(flat_values)
        max_val = max(flat_values)
        
        # 允许 [0, 1] 或 [0, 255] 范围
        if not ((0 <= min_val <= 1 and 0 <= max_val <= 1) or 
                (0 <= min_val <= 255 and 0 <= max_val <= 255)):
            raise ValueError(
                f"像素值范围必须在 [0, 1] 或 [0, 255]，"
                f"当前范围: [{min_val:.2f}, {max_val:.2f}]"
            )
        
        return v

class ConfigUpdateResponse(BaseModel):
    """配置更新响应"""
    status: str
    message: str
    config: ABConfig

class PredictResponse(BaseModel):
    """预测响应"""
    predictions: List[List[float]]
    model_selected: str
    strategy: str
    latency_ms: float
    confidence: float
    request_id: str

class MetricsResponse(BaseModel):
    """指标响应"""
    prometheus_endpoint: str
    status: str
    exposed_metrics: List[str]

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    timestamp: str
    models: Optional[Dict[str, str]] = None
    service: Optional[str] = None
    uptime_seconds: Optional[float] = None

class ErrorResponse(BaseModel):
    """错误响应"""
    error: str
    message: Optional[str] = None
    request_id: Optional[str] = None

class RollbackResponse(BaseModel):
    """配置回滚响应"""
    status: str
    message: str
    current_config: Optional[Dict[str, Any]] = None

# Prometheus指标定义（直接使用prometheus_client，不使用bentoml.metrics）
# 1. 请求总数（按模型、策略、状态标签）
REQUEST_COUNT = Counter(
    'ab_test_requests_total',
    'Total number of A/B test requests',
    ['model', 'strategy', 'status']
)

# 2. 推理延迟直方图（按模型标签，10个以上bucket）
INFERENCE_LATENCY = Histogram(
    'ab_test_inference_latency_ms',
    'Inference latency in milliseconds',
    ['model'],
    buckets=[1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
)

# 3. 预测置信度直方图（按模型标签）
PREDICTION_CONFIDENCE = Histogram(
    'ab_test_prediction_confidence',
    'Prediction confidence score',
    ['model'],
    buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 1.0]
)

# 4. 当前权重Gauge（按模型）
CURRENT_WEIGHT = Gauge(
    'ab_test_model_weight_percent',
    'Current model weight percentage',
    ['model']
)

# 5. 配置更新计数器
CONFIG_UPDATE_COUNT = Counter(
    'ab_test_config_updates_total',
    'Total number of configuration updates'
)

# 6. 错误计数器（按错误类型）
ERROR_COUNT = Counter(
    'ab_test_errors_total',
    'Total number of errors by type',
    ['error_type']
)

# 7. 推理超时计数器
TIMEOUT_COUNT = Counter(
    'ab_test_timeouts_total',
    'Total number of inference timeouts'
)

# 8. 模型预热完成状态Gauge
MODEL_READY = Gauge(
    'ab_test_model_ready',
    'Model readiness status (1=ready, 0=not ready)',
    ['model']
)

# A/B测试分流策略枚举
class Strategy(str, Enum):
    WEIGHTED_RANDOM = "weighted_random"
    FEATURE_ROUTING = "feature_routing"
    TIME_WINDOW = "time_window"
    FULL_SWITCH = "full_switch"

# 请求ID生成器
def generate_request_id() -> str:
    import secrets
    return f"req_{int(time.time() * 1000)}_{secrets.token_hex(4)}"

# BentoML服务定义
@bentoml.service(
    resources={"cpu": "4", "memory": "8Gi"},
    workers=1
)
class ABTestService:
    """TensorFlow多模型A/B测试服务"""
    
    # 模型加载
    def __init__(self):
        logger.info("初始化A/B测试服务...")
        
        # 初始化模型状态为未就绪
        MODEL_READY.labels(model="model_a").set(0)
        MODEL_READY.labels(model="model_b").set(0)
        
        # 加载模型
        try:
            self.model_a = bentoml.tensorflow.load_model("mnist_model_a:latest")
            logger.info("Model A 加载成功")
            MODEL_READY.labels(model="model_a").set(1)
        except Exception as e:
            logger.error(f"加载Model A失败: {e}")
            ERROR_COUNT.labels(error_type="model_error").inc()
            self.model_a = None
        
        try:
            self.model_b = bentoml.tensorflow.load_model("mnist_model_b:latest")
            logger.info("Model B 加载成功")
            MODEL_READY.labels(model="model_b").set(1)
        except Exception as e:
            logger.error(f"加载Model B失败: {e}")
            ERROR_COUNT.labels(error_type="model_error").inc()
            self.model_b = None
        
        # 配置管理
        self._config_lock = threading.Lock()
        self._current_config = ABConfig(
            strategy="weighted_random",
            model_a_weight=50,
            model_b_weight=50,
            time_window_minutes=10
        )
        self._previous_config = None
        self._service_start_time = datetime.now()
        
        # 初始化权重Gauge
        CURRENT_WEIGHT.labels(model="model_a").set(50)
        CURRENT_WEIGHT.labels(model="model_b").set(50)
        
        logger.info("A/B测试服务初始化完成")
    
    def is_ready(self) -> bool:
        """检查服务是否就绪"""
        return self.model_a is not None and self.model_b is not None
    
    def get_config(self) -> ABConfig:
        """获取当前配置"""
        with self._config_lock:
            return ABConfig(**self._current_config.dict())
    
    def update_config(self, new_config: ABConfig) -> bool:
        """更新配置（线程安全）"""
        with self._config_lock:
            self._previous_config = ABConfig(**self._current_config.dict())
            self._current_config = new_config
            
            # 更新Prometheus指标
            CURRENT_WEIGHT.labels(model="model_a").set(new_config.model_a_weight)
            CURRENT_WEIGHT.labels(model="model_b").set(new_config.model_b_weight)
            CONFIG_UPDATE_COUNT.inc()
            
            logger.info(f"配置已更新: {new_config.dict()}")
            return True
    
    def rollback_config(self) -> Optional[ABConfig]:
        """回滚到上一个配置"""
        with self._config_lock:
            if self._previous_config is None:
                return None
            
            temp_config = ABConfig(**self._current_config.dict())
            self._current_config = ABConfig(**self._previous_config.dict())
            self._previous_config = temp_config
            
            # 更新Prometheus指标
            CURRENT_WEIGHT.labels(model="model_a").set(self._current_config.model_a_weight)
            CURRENT_WEIGHT.labels(model="model_b").set(self._current_config.model_b_weight)
            CONFIG_UPDATE_COUNT.inc()
            
            logger.info(f"配置已回滚: {self._current_config.dict()}")
            return self._current_config
    
    def _select_model(self, user_id: Optional[str] = None) -> str:
        """根据分流策略选择模型"""
        config = self.get_config()
        strategy = config.strategy
        
        if strategy == Strategy.FULL_SWITCH:
            return config.current_model or "model_a"
        
        elif strategy == Strategy.WEIGHTED_RANDOM:
            return "model_a" if np.random.randint(0, 100) < config.model_a_weight else "model_b"
        
        elif strategy == Strategy.FEATURE_ROUTING:
            if user_id is None:
                # 如果没有user_id，回退到加权随机
                return "model_a" if np.random.randint(0, 100) < config.model_a_weight else "model_b"
            
            # 基于user_id哈希的一致性路由
            hash_val = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100
            return "model_a" if hash_val < config.model_a_weight else "model_b"
        
        elif strategy == Strategy.TIME_WINDOW:
            # 按时间窗口轮流切换
            elapsed = datetime.now() - self._service_start_time
            window_number = int(elapsed.total_seconds() // (config.time_window_minutes * 60))
            return "model_a" if window_number % 2 == 0 else "model_b"
        
        else:
            # 默认策略
            logger.warning(f"未知策略 {strategy}，使用默认随机")
            return "model_a" if np.random.randint(0, 100) < 50 else "model_b"
    
    def _normalize_input(self, instances: List) -> np.ndarray:
        """归一化输入数据到[0, 1]范围"""
        arr = np.array(instances, dtype=np.float32)
        
        # 检查是否需要归一化（最大值>1）
        max_val = arr.max()
        if max_val > 1.0:
            arr = arr / 255.0
        
        return arr
    
    def _predict_with_model(self, model, input_data: np.ndarray) -> tuple[List[List[float]], float, float]:
        """使用指定模型进行预测"""
        start_time = time.time()
        
        # 执行预测
        predictions = model.predict(input_data, verbose=0)
        
        # 计算指标
        latency_ms = (time.time() - start_time) * 1000
        confidence = float(np.mean(np.max(predictions, axis=1)))
        
        return predictions.tolist(), latency_ms, confidence
    
    def _log_prediction(self, request_id: str, user_id: Optional[str], model_selected: str, 
                       strategy: str, latency_ms: float, confidence: float, 
                       prediction: List, actual_latency: float):
        """结构化日志记录"""
        log_data = {
            "request_id": request_id,
            "user_id": user_id or "unknown",
            "model_selected": model_selected,
            "strategy": strategy,
            "latency_ms": round(latency_ms, 2),
            "confidence": round(confidence, 4),
            "actual_model_latency": round(actual_latency, 2),
            "timestamp": datetime.now().isoformat()
        }
        logger.info(f"Prediction: {json.dumps(log_data)}")
    
    # API端点定义
    
    @bentoml.api(route="/predict", input_spec=PredictRequest, output_spec=PredictResponse)
    def predict(self, ctx: bentoml.Context, request: PredictRequest):
        """A/B分流预测端点"""
        if not self.is_ready():
            ctx.response.status_code = 503
            ERROR_COUNT.labels(error_type="service_unavailable").inc()
            return {"error": "服务不可用，模型未就绪"}
        
        request_id = request.request_id or generate_request_id()
        config = self.get_config()
        
        try:
            # 输入预处理
            input_data = self._normalize_input(request.instances)
            
            # 选择模型
            model_name = self._select_model(request.user_id)
            model = self.model_a if model_name == "model_a" else self.model_b
            
            if model is None:
                ctx.response.status_code = 503
                ERROR_COUNT.labels(error_type="service_unavailable").inc()
                REQUEST_COUNT.labels(model=model_name, strategy=config.strategy, status="error").inc()
                return {"error": f"{model_name} 不可用"}
            
            # 执行预测
            overall_start = time.time()
            predictions, inference_latency, confidence = self._predict_with_model(model, input_data)
            overall_latency = (time.time() - overall_start) * 1000
            
            # 更新Prometheus指标
            REQUEST_COUNT.labels(model=model_name, strategy=config.strategy, status="success").inc()
            INFERENCE_LATENCY.labels(model=model_name).observe(inference_latency)
            PREDICTION_CONFIDENCE.labels(model=model_name).observe(confidence)
            
            # 结构化日志
            self._log_prediction(
                request_id, request.user_id, model_name, config.strategy,
                overall_latency, confidence, predictions, inference_latency
            )
            
            return {
                "predictions": predictions,
                "model_selected": model_name,
                "strategy": config.strategy,
                "latency_ms": round(overall_latency, 2),
                "confidence": round(confidence, 4),
                "request_id": request_id
            }
        
        except Exception as e:
            logger.error(f"预测错误: {str(e)}\n{traceback.format_exc()}")
            ERROR_COUNT.labels(error_type="prediction_error").inc()
            REQUEST_COUNT.labels(model="unknown", strategy=config.strategy, status="error").inc()
            ctx.response.status_code = 500
            return {"error": str(e), "request_id": request_id}
    
    @bentoml.api(route="/predict/model_a", input_spec=PredictRequest, output_spec=PredictResponse)
    def predict_model_a(self, ctx: bentoml.Context, request: PredictRequest):
        """强制使用Model A进行预测"""
        if self.model_a is None:
            ctx.response.status_code = 503
            ERROR_COUNT.labels(error_type="service_unavailable").inc()
            return {"error": "Model A 不可用"}
        
        request_id = request.request_id or generate_request_id()
        
        try:
            input_data = self._normalize_input(request.instances)
            
            overall_start = time.time()
            predictions, inference_latency, confidence = self._predict_with_model(self.model_a, input_data)
            overall_latency = (time.time() - overall_start) * 1000
            
            # 更新指标
            REQUEST_COUNT.labels(model="model_a", strategy="forced", status="success").inc()
            INFERENCE_LATENCY.labels(model="model_a").observe(inference_latency)
            PREDICTION_CONFIDENCE.labels(model="model_a").observe(confidence)
            
            return {
                "predictions": predictions,
                "model_selected": "model_a",
                "strategy": "forced",
                "latency_ms": round(overall_latency, 2),
                "confidence": round(confidence, 4),
                "request_id": request_id
            }
        
        except Exception as e:
            logger.error(f"Model A预测错误: {str(e)}\n{traceback.format_exc()}")
            ERROR_COUNT.labels(error_type="prediction_error").inc()
            ctx.response.status_code = 500
            return {"error": str(e), "request_id": request_id}
    
    @bentoml.api(route="/predict/model_b", input_spec=PredictRequest, output_spec=PredictResponse)
    def predict_model_b(self, ctx: bentoml.Context, request: PredictRequest):
        """强制使用Model B进行预测"""
        if self.model_b is None:
            ctx.response.status_code = 503
            ERROR_COUNT.labels(error_type="service_unavailable").inc()
            return {"error": "Model B 不可用"}
        
        request_id = request.request_id or generate_request_id()
        
        try:
            input_data = self._normalize_input(request.instances)
            
            overall_start = time.time()
            predictions, inference_latency, confidence = self._predict_with_model(self.model_b, input_data)
            overall_latency = (time.time() - overall_start) * 1000
            
            # 更新指标
            REQUEST_COUNT.labels(model="model_b", strategy="forced", status="success").inc()
            INFERENCE_LATENCY.labels(model="model_b").observe(inference_latency)
            PREDICTION_CONFIDENCE.labels(model="model_b").observe(confidence)
            
            return {
                "predictions": predictions,
                "model_selected": "model_b",
                "strategy": "forced",
                "latency_ms": round(overall_latency, 2),
                "confidence": round(confidence, 4),
                "request_id": request_id
            }
        
        except Exception as e:
            logger.error(f"Model B预测错误: {str(e)}\n{traceback.format_exc()}")
            ERROR_COUNT.labels(error_type="prediction_error").inc()
            ctx.response.status_code = 500
            return {"error": str(e), "request_id": request_id}
    
    @bentoml.api(route="/ab/config")
    def get_ab_config(self):
        """获取当前A/B配置"""
        config = self.get_config()
        return {
            "current_config": config.dict(),
            "previous_config": self._previous_config.dict() if self._previous_config else None
        }
    
    @bentoml.api(route="/ab/config", input_spec=ABConfig, output_spec=ConfigUpdateResponse)
    def update_ab_config(self, ctx: bentoml.Context, new_config: ABConfig):
        """更新A/B配置"""
        try:
            self.update_config(new_config)
            return {
                "status": "success",
                "message": "配置更新成功",
                "config": new_config.dict()
            }
        except Exception as e:
            logger.error(f"配置更新错误: {str(e)}\n{traceback.format_exc()}")
            ERROR_COUNT.labels(error_type="config_error").inc()
            ctx.response.status_code = 409
            return {
                "status": "error",
                "message": str(e)
            }
    
    @bentoml.api(route="/ab/metrics", output_spec=MetricsResponse)
    def get_ab_metrics(self):
        """获取A/B测试统计指标"""
        # 这里返回简化的统计数据
        # 实际生产环境应该从Prometheus查询
        return {
            "prometheus_endpoint": "/metrics",
            "status": "metrics_available",
            "exposed_metrics": [
                "ab_test_requests_total",
                "ab_test_inference_latency_ms",
                "ab_test_prediction_confidence",
                "ab_test_model_weight_percent",
                "ab_test_config_updates_total",
                "ab_test_errors_total",
                "ab_test_timeouts_total",
                "ab_test_model_ready"
            ]
        }
    
    @bentoml.api(route="/health", output_spec=HealthResponse)
    def health_check(self):
        """健康检查端点"""
        ready = self.is_ready()
        return {
            "status": "healthy" if ready else "unhealthy",
            "timestamp": datetime.now().isoformat(),
            "models": {
                "model_a": "ready" if self.model_a else "not_ready",
                "model_b": "ready" if self.model_b else "not_ready"
            },
            "service": "ab_test_service"
        }
    
    @bentoml.api(route="/health/ready", output_spec=HealthResponse)
    def readiness_probe(self, ctx: bentoml.Context):
        """就绪探针 - Kubernetes使用"""
        if self.is_ready():
            return {
                "status": "ready",
                "timestamp": datetime.now().isoformat()
            }
        else:
            ctx.response.status_code = 503
            return {
                "status": "not_ready",
                "timestamp": datetime.now().isoformat()
            }
    
    @bentoml.api(route="/health/live", output_spec=HealthResponse)
    def liveness_probe(self):
        """存活探针 - Kubernetes使用"""
        return {
            "status": "alive",
            "timestamp": datetime.now().isoformat(),
            "uptime_seconds": (datetime.now() - self._service_start_time).total_seconds()
        }
    
    @bentoml.api(route="/ab/rollback", output_spec=RollbackResponse)
    def rollback_config_endpoint(self, ctx: bentoml.Context):
        """一键回滚到上一个配置"""
        rolled_back_config = self.rollback_config()
        if rolled_back_config is None:
            ctx.response.status_code = 400
            return {
                "status": "error",
                "message": "没有可回滚的配置"
            }
        
        return {
            "status": "success",
            "message": "配置已回滚到上一个版本",
            "current_config": rolled_back_config.dict()
        }

# Note: Metrics endpoint should be accessed via BentoML's built-in metrics endpoint
# or using a custom ASGI app mount