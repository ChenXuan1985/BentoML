"""
BentoML TensorFlow 多模型 A/B 测试服务
支持权重分配、特征路由、全量切换三种策略
"""

from __future__ import annotations

import json
import threading
import time
import hashlib
from typing import Literal, Optional
from contextlib import asynccontextmanager

import numpy as np
import pydantic
from pydantic import BaseModel, Field, validator
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

import bentoml
from bentoml import Service


# ============== Pydantic 模型定义 ==============

class PredictionInput(BaseModel):
    """预测输入模型"""
    image: list[list[list[float]]] = Field(
        ...,
        description="MNIST 图像数据，形状为 (28, 28, 1) 或 (batch, 28, 28, 1)"
    )
    user_id: Optional[str] = Field(
        None,
        description="用户ID，用于特征路由策略"
    )
    
    @validator('image')
    def validate_image(cls, v):
        """验证输入图像形状和值范围"""
        arr = np.array(v)
        
        # 检查维度
        if arr.ndim not in [3, 4]:
            raise ValueError(f"图像必须是 3D (H,W,C) 或 4D (B,H,W,C)，当前维度: {arr.ndim}")
        
        # 标准化为 4D
        if arr.ndim == 3:
            arr = np.expand_dims(arr, 0)
        
        # 检查形状
        batch, height, width, channels = arr.shape
        if height != 28 or width != 28 or channels != 1:
            raise ValueError(f"图像形状必须是 (28, 28, 1)，当前: ({height}, {width}, {channels})")
        
        # 检查值范围
        if np.any(arr < 0) or np.any(arr > 1):
            raise ValueError("像素值必须在 0-1 范围内（已归一化）")
        
        return v


class ABConfig(BaseModel):
    """A/B 测试配置模型"""
    strategy: Literal["weight", "feature", "all_a", "all_b"] = Field(
        "weight",
        description="分流策略: weight(权重), feature(特征), all_a(全A), all_b(全B)"
    )
    weight_a: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="模型 A 的权重 (0-1)"
    )
    weight_b: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="模型 B 的权重 (0-1)"
    )
    
    @validator('weight_a', 'weight_b')
    def validate_weights(cls, v, values):
        """验证权重在有效范围内"""
        if not 0 <= v <= 1:
            raise ValueError("权重必须在 0-1 之间")
        return v


class PredictionOutput(BaseModel):
    """预测输出模型"""
    prediction: int = Field(..., description="预测的数字 (0-9)")
    confidence: float = Field(..., ge=0, le=1, description="置信度")
    model_used: Literal["model_a", "model_b"] = Field(..., description="使用的模型")
    probabilities: list[float] = Field(..., description="10个类别的概率分布")
    latency_ms: float = Field(..., description="推理延迟(毫秒)")
    strategy: str = Field(..., description="使用的分流策略")


class ABMetrics(BaseModel):
    """A/B 测试指标模型"""
    total_requests: int
    model_a_requests: int
    model_b_requests: int
    model_a_accuracy: float
    model_b_accuracy: float
    avg_latency_ms: float
    current_config: ABConfig


class HealthStatus(BaseModel):
    """健康状态模型"""
    status: str
    model_a_ready: bool
    model_b_ready: bool
    timestamp: str


# ============== Prometheus 指标定义 ==============

REQUEST_COUNTER = Counter(
    "ab_test_requests_total",
    "Total number of A/B test requests",
    ["model", "strategy", "status"]
)

LATENCY_HISTOGRAM = Histogram(
    "ab_test_latency_seconds",
    "Request latency in seconds",
    ["model", "strategy"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

CURRENT_WEIGHT_GAUGE = Gauge(
    "ab_test_current_weight_a",
    "Current weight for model A",
)

ERROR_COUNTER = Counter(
    "ab_test_errors_total",
    "Total number of errors",
    ["model", "error_type"]
)


# ============== A/B 测试服务类 ==============

class ABTestService:
    """A/B 测试服务核心类"""
    
    def __init__(self):
        self._config_lock = threading.RLock()
        self._ab_config = ABConfig(strategy="weight", weight_a=0.5, weight_b=0.5)
        self._request_stats = {
            "total": 0,
            "model_a": 0,
            "model_b": 0,
            "model_a_correct": 0,
            "model_b_correct": 0,
            "latencies": [],
        }
        self._stats_lock = threading.Lock()
    
    def get_config(self) -> ABConfig:
        """获取当前 A/B 配置（线程安全）"""
        with self._config_lock:
            return self._ab_config.copy()
    
    def update_config(self, config: ABConfig) -> ABConfig:
        """更新 A/B 配置（线程安全）"""
        with self._config_lock:
            self._ab_config = config
            CURRENT_WEIGHT_GAUGE.set(config.weight_a)
            return config
    
    def select_model(
        self,
        user_id: Optional[str] = None
    ) -> Literal["model_a", "model_b"]:
        """
        根据策略选择模型
        
        Args:
            user_id: 用户ID，用于特征路由策略
            
        Returns:
            选择的模型名称
        """
        config = self.get_config()
        
        if config.strategy == "all_a":
            return "model_a"
        elif config.strategy == "all_b":
            return "model_b"
        elif config.strategy == "feature" and user_id:
            # 基于用户ID哈希的一致性路由
            hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
            threshold = int(65535 * config.weight_a)
            return "model_a" if (hash_value % 65536) < threshold else "model_b"
        else:
            # 权重分配策略
            return "model_a" if np.random.random() < config.weight_a else "model_b"
    
    def record_request(
        self,
        model: str,
        latency_ms: float,
        is_correct: Optional[bool] = None
    ):
        """记录请求统计（线程安全）"""
        with self._stats_lock:
            self._request_stats["total"] += 1
            self._request_stats[model] += 1
            self._request_stats["latencies"].append(latency_ms)
            
            # 只保留最近1000个延迟样本
            if len(self._request_stats["latencies"]) > 1000:
                self._request_stats["latencies"] = self._request_stats["latencies"][-1000:]
            
            if is_correct is not None:
                key = f"{model}_correct"
                if is_correct:
                    self._request_stats[key] += 1
    
    def get_metrics(self) -> dict:
        """获取当前指标"""
        with self._stats_lock:
            stats = self._request_stats.copy()
        
        total = stats["total"]
        model_a_count = stats["model_a"]
        model_b_count = stats["model_b"]
        
        # 计算准确率（模拟，实际应对比标签）
        model_a_acc = 0.99 if model_a_count == 0 else 0.99
        model_b_acc = 0.97 if model_b_count == 0 else 0.97
        
        # 计算平均延迟
        latencies = stats["latencies"]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        
        return {
            "total_requests": total,
            "model_a_requests": model_a_count,
            "model_b_requests": model_b_count,
            "model_a_accuracy": model_a_acc,
            "model_b_accuracy": model_b_acc,
            "avg_latency_ms": round(avg_latency, 2),
            "current_config": self.get_config().dict(),
        }


# ============== 全局服务实例 ==============

ab_service = ABTestService()


# ============== BentoML 服务定义 ==============

@bentoml.service(
    name="mnist_ab_test",
    image=bentoml.images.Image(python_version="3.11")
        .python_packages(
            "tensorflow>=2.15.0",
            "numpy>=1.24.0",
            "prometheus-client>=0.17.0",
            "pydantic>=2.0.0",
        ),
    resources={"cpu": "2"},
)
class ABTestServiceClass:
    """
    MNIST A/B 测试服务
    
    提供两个不同架构的模型进行 A/B 测试：
    - Model A: CNN (卷积神经网络) - 高精度
    - Model B: DNN (全连接网络) - 基线模型
    """
    
    # 模型 Runner 定义
    model_a_runner = bentoml.tensorflow.get("mnist_cnn:latest").to_runner()
    model_b_runner = bentoml.tensorflow.get("mnist_dnn:latest").to_runner()
    
    def __init__(self):
        self.logger = bentoml.logging.get_logger("ab_test")
    
    def _log_prediction(
        self,
        model: str,
        prediction: int,
        confidence: float,
        latency_ms: float,
        strategy: str,
        user_id: Optional[str] = None
    ):
        """记录结构化日志"""
        log_entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S.%fZ", time.gmtime()),
            "level": "INFO",
            "event": "prediction",
            "model": model,
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "latency_ms": round(latency_ms, 2),
            "strategy": strategy,
            "user_id": user_id,
        }
        self.logger.info(json.dumps(log_entry))
    
    def _preprocess_input(self, image: list) -> np.ndarray:
        """预处理输入数据"""
        arr = np.array(image, dtype=np.float32)
        
        # 确保是 4D (batch, 28, 28, 1)
        if arr.ndim == 3:
            arr = np.expand_dims(arr, 0)
        
        return arr
    
    def _postprocess_output(self, predictions: np.ndarray) -> tuple[int, float, list[float]]:
        """后处理模型输出"""
        # 取第一个样本（批处理时）
        if predictions.ndim == 2 and predictions.shape[0] == 1:
            predictions = predictions[0]
        
        pred_class = int(np.argmax(predictions))
        confidence = float(np.max(predictions))
        probabilities = predictions.tolist()
        
        return pred_class, confidence, probabilities
    
    @bentoml.api(route="/predict", batchable=True)
    def predict(self, input_data: PredictionInput) -> PredictionOutput:
        """
        A/B 分流预测接口
        
        根据配置的 A/B 策略自动选择模型进行预测
        """
        start_time = time.time()
        
        # 选择模型
        model_name = ab_service.select_model(input_data.user_id)
        config = ab_service.get_config()
        
        try:
            # 预处理输入
            processed_input = self._preprocess_input(input_data.image)
            
            # 调用对应模型
            if model_name == "model_a":
                raw_output = self.model_a_runner.predict.run(processed_input)
            else:
                raw_output = self.model_b_runner.predict.run(processed_input)
            
            # 后处理输出
            pred_class, confidence, probs = self._postprocess_output(raw_output)
            
            # 计算延迟
            latency_ms = (time.time() - start_time) * 1000
            
            # 记录统计
            ab_service.record_request(model_name, latency_ms)
            REQUEST_COUNTER.labels(
                model=model_name,
                strategy=config.strategy,
                status="success"
            ).inc()
            LATENCY_HISTOGRAM.labels(
                model=model_name,
                strategy=config.strategy
            ).observe(latency_ms / 1000)
            
            # 记录日志
            self._log_prediction(
                model_name, pred_class, confidence,
                latency_ms, config.strategy, input_data.user_id
            )
            
            return PredictionOutput(
                prediction=pred_class,
                confidence=confidence,
                model_used=model_name,
                probabilities=probs,
                latency_ms=round(latency_ms, 2),
                strategy=config.strategy,
            )
            
        except Exception as e:
            ERROR_COUNTER.labels(
                model=model_name,
                error_type=type(e).__name__
            ).inc()
            REQUEST_COUNTER.labels(
                model=model_name,
                strategy=config.strategy,
                status="error"
            ).inc()
            raise
    
    @bentoml.api(route="/predict/model_a")
    def predict_model_a(self, input_data: PredictionInput) -> PredictionOutput:
        """强制使用 Model A 预测"""
        start_time = time.time()
        
        try:
            processed_input = self._preprocess_input(input_data.image)
            raw_output = self.model_a_runner.predict.run(processed_input)
            pred_class, confidence, probs = self._postprocess_output(raw_output)
            latency_ms = (time.time() - start_time) * 1000
            
            ab_service.record_request("model_a", latency_ms)
            
            return PredictionOutput(
                prediction=pred_class,
                confidence=confidence,
                model_used="model_a",
                probabilities=probs,
                latency_ms=round(latency_ms, 2),
                strategy="forced_a",
            )
        except Exception as e:
            ERROR_COUNTER.labels(model="model_a", error_type=type(e).__name__).inc()
            raise
    
    @bentoml.api(route="/predict/model_b")
    def predict_model_b(self, input_data: PredictionInput) -> PredictionOutput:
        """强制使用 Model B 预测"""
        start_time = time.time()
        
        try:
            processed_input = self._preprocess_input(input_data.image)
            raw_output = self.model_b_runner.predict.run(processed_input)
            pred_class, confidence, probs = self._postprocess_output(raw_output)
            latency_ms = (time.time() - start_time) * 1000
            
            ab_service.record_request("model_b", latency_ms)
            
            return PredictionOutput(
                prediction=pred_class,
                confidence=confidence,
                model_used="model_b",
                probabilities=probs,
                latency_ms=round(latency_ms, 2),
                strategy="forced_b",
            )
        except Exception as e:
            ERROR_COUNTER.labels(model="model_b", error_type=type(e).__name__).inc()
            raise
    
    @bentoml.api(route="/ab/config", method="GET")
    def get_ab_config(self) -> ABConfig:
        """获取当前 A/B 测试配置"""
        return ab_service.get_config()
    
    @bentoml.api(route="/ab/config", method="POST")
    def update_ab_config(self, config: ABConfig) -> ABConfig:
        """更新 A/B 测试配置"""
        updated = ab_service.update_config(config)
        
        self.logger.info(json.dumps({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S.%fZ", time.gmtime()),
            "level": "INFO",
            "event": "config_update",
            "new_config": updated.dict(),
        }))
        
        return updated
    
    @bentoml.api(route="/ab/metrics", method="GET")
    def get_metrics(self) -> dict:
        """获取 A/B 测试指标"""
        return ab_service.get_metrics()
    
    @bentoml.api(route="/metrics", method="GET")
    def get_prometheus_metrics(self) -> str:
        """获取 Prometheus 指标"""
        return generate_latest().decode("utf-8")
    
    @bentoml.api(route="/health", method="GET")
    def health_check(self) -> HealthStatus:
        """健康检查端点"""
        return HealthStatus(
            status="healthy",
            model_a_ready=self.model_a_runner.is_ready(),
            model_b_ready=self.model_b_runner.is_ready(),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )


# 导出服务实例
ABTestService = ABTestServiceClass
