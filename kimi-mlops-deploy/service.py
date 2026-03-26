"""
BentoML 服务实现
- 预测API: 支持单个/批量预测，启用自适应批处理
- 健康检查: 服务状态、模型状态、内存使用
- 修复: 正确的 Prometheus 指标实现
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import List, Dict, Any
from contextlib import asynccontextmanager

import numpy as np
import psutil
from pydantic import BaseModel, Field, validator

import bentoml
from bentoml import Service
from bentoml._internal.context import ServiceContext

# 修复: 正确的 Prometheus 指标导入和创建
# 使用 bentoml.metrics 模块而不是直接使用 prometheus_client
from bentoml._internal.utils.metrics import exponential_buckets
from prometheus_client import Counter, Histogram, Gauge, Info, generate_latest, CONTENT_TYPE_LATEST


# ============================================================================
# Pydantic 模型定义 (输入验证)
# ============================================================================

class IrisFeatures(BaseModel):
    """单个 Iris 样本的特征"""
    sepal_length: float = Field(..., ge=0.0, le=10.0, description="花萼长度(cm)")
    sepal_width: float = Field(..., ge=0.0, le=10.0, description="花萼宽度(cm)")
    petal_length: float = Field(..., ge=0.0, le=10.0, description="花瓣长度(cm)")
    petal_width: float = Field(..., ge=0.0, le=10.0, description="花瓣宽度(cm)")
    
    def to_numpy(self) -> np.ndarray:
        return np.array([[self.sepal_length, self.sepal_width, 
                         self.petal_length, self.petal_width]])


class IrisInput(BaseModel):
    """预测输入 - 支持单个或批量"""
    samples: List[IrisFeatures] = Field(..., min_items=1, max_items=1000, 
                                        description="样本列表")
    
    @validator('samples')
    def validate_samples(cls, v):
        if len(v) == 0:
            raise ValueError("至少需要提供一个样本")
        return v
    
    def to_numpy(self) -> np.ndarray:
        return np.array([[s.sepal_length, s.sepal_width, 
                         s.petal_length, s.petal_width] for s in self.samples])


class PredictionResult(BaseModel):
    """单个预测结果"""
    class_id: int = Field(..., description="预测的类别ID")
    class_name: str = Field(..., description="类别名称")
    probabilities: Dict[str, float] = Field(..., description="各类别概率")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度")


class IrisOutput(BaseModel):
    """预测输出"""
    request_id: str = Field(..., description="请求ID")
    predictions: List[PredictionResult] = Field(..., description="预测结果列表")
    batch_size: int = Field(..., description="批量大小")
    processing_time_ms: float = Field(..., description="处理时间(毫秒)")


class HealthStatus(BaseModel):
    """健康检查响应"""
    status: str = Field(..., description="服务状态")
    model_loaded: bool = Field(..., description="模型是否加载")
    model_version: str | None = Field(None, description="模型版本")
    memory_usage_mb: float = Field(..., description="内存使用(MB)")
    cpu_percent: float = Field(..., description="CPU使用率")
    uptime_seconds: float = Field(..., description="运行时间(秒)")


# ============================================================================
# 修复: 正确的 Prometheus 指标定义
# 在服务启动时创建，避免 API 误用
# ============================================================================

# 请求计数器 - 按状态码和端点分类
REQUEST_COUNT = Counter(
    "iris_service_requests_total",
    "Total number of requests",
    ["endpoint", "status"]
)

# 请求延迟直方图 - 使用指数桶
REQUEST_LATENCY = Histogram(
    "iris_service_request_duration_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=exponential_buckets(0.001, 2, 15)  # 1ms ~ 16s
)

# 批量大小统计
BATCH_SIZE = Histogram(
    "iris_service_batch_size",
    "Size of prediction batches",
    buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000]
)

# 预测类别分布
PREDICTION_CLASS = Counter(
    "iris_service_predictions_by_class_total",
    "Total predictions by class",
    ["class_name"]
)

# 内存使用
MEMORY_USAGE = Gauge(
    "iris_service_memory_usage_bytes",
    "Current memory usage in bytes"
)

# 服务信息
SERVICE_INFO = Info(
    "iris_service_info",
    "Service information"
)


# ============================================================================
# 日志配置
# ============================================================================

class JSONFormatter(logging.Formatter):
    """JSON 结构化日志格式化器"""
    
    def format(self, record: logging.LogRecord) -> str:
        import json
        
        log_data = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
        }
        
        # 添加额外字段
        if hasattr(record, "extra_data"):
            log_data.update(record.extra_data)
        
        # 添加异常信息
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_data, ensure_ascii=False)


def setup_logging():
    """配置结构化日志"""
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    
    logger = logging.getLogger("iris_service")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    
    return logger


logger = setup_logging()


# ============================================================================
# 预测分布监控
# ============================================================================

class PredictionMonitor:
    """简单预测分布监控"""
    
    def __init__(self, threshold: float = 0.2):
        self.class_counts: Dict[str, int] = {"setosa": 0, "versicolor": 0, "virginica": 0}
        self.total = 0
        self.threshold = threshold
        self.baseline = {"setosa": 0.33, "versicolor": 0.33, "virginica": 0.34}
    
    def update(self, class_name: str):
        """更新类别计数"""
        if class_name in self.class_counts:
            self.class_counts[class_name] += 1
            self.total += 1
    
    def check_drift(self) -> List[str]:
        """检查分布漂移，返回警告列表"""
        if self.total < 100:  # 样本太少不检查
            return []
        
        warnings = []
        for class_name, count in self.class_counts.items():
            actual_ratio = count / self.total
            expected_ratio = self.baseline[class_name]
            deviation = abs(actual_ratio - expected_ratio)
            
            if deviation > self.threshold:
                warnings.append(
                    f"类别 '{class_name}' 分布偏离: "
                    f"实际 {actual_ratio:.2%}, 期望 {expected_ratio:.2%}, "
                    f"偏差 {deviation:.2%}"
                )
        
        return warnings
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        if self.total == 0:
            return {"total": 0, "distribution": {}}
        
        return {
            "total": self.total,
            "distribution": {
                name: count / self.total 
                for name, count in self.class_counts.items()
            }
        }


# ============================================================================
# BentoML 服务
# ============================================================================

# 服务启动时间
_service_start_time = time.time()

# 预测监控器
_prediction_monitor = PredictionMonitor(threshold=0.2)


@bentoml.service(
    name="iris_classifier_service",
    image=bentoml.images.Image(python_version="3.11")
        .python_packages(
            "scikit-learn>=1.3.0",
            "numpy>=1.24.0",
            "pydantic>=2.0.0",
            "psutil>=5.9.0"
        )
)
class IrisClassifierService:
    """Iris 分类器服务"""
    
    # 模型引用 - BentoML 会自动加载
    model_ref = bentoml.models.get("iris_classifier:latest")
    
    def __init__(self):
        """初始化服务"""
        self.model = None
        self.model_metadata = {}
        self.class_names = ["setosa", "versicolor", "virginica"]
        
        # 设置服务信息
        SERVICE_INFO.info({
            "service_name": "iris_classifier_service",
            "model_tag": str(self.model_ref.tag) if self.model_ref else "unknown"
        })
        
        logger.info("服务初始化完成", extra={"extra_data": {"model_tag": str(self.model_ref.tag)}})
    
    @bentoml.on_startup
    def load_model(self):
        """加载模型"""
        try:
            self.model = bentoml.sklearn.load_model(self.model_ref)
            self.model_metadata = self.model_ref.info.metadata
            
            logger.info(
                "模型加载成功",
                extra={
                    "extra_data": {
                        "model_version": self.model_metadata.get("version"),
                        "accuracy": self.model_metadata.get("accuracy")
                    }
                }
            )
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def _predict_internal(self, features: np.ndarray) -> List[PredictionResult]:
        """内部预测逻辑"""
        # 获取预测结果和概率
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)
        
        results = []
        for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
            class_id = int(pred)
            class_name = self.class_names[class_id]
            
            # 更新监控
            _prediction_monitor.update(class_name)
            PREDICTION_CLASS.labels(class_name=class_name).inc()
            
            # 构建概率字典
            prob_dict = {
                name: float(prob) 
                for name, prob in zip(self.class_names, probs)
            }
            
            results.append(PredictionResult(
                class_id=class_id,
                class_name=class_name,
                probabilities=prob_dict,
                confidence=float(probs[class_id])
            ))
        
        return results
    
    @bentoml.api(
        route="/predict",
        input_spec=IrisInput,
        output_spec=IrisOutput,
        batchable=True,
        batch_dim=0,
        max_batch_size=100,
        max_latency_ms=100
    )
    def predict(self, input_data: IrisInput, ctx: ServiceContext) -> IrisOutput:
        """
        预测 API - 支持自适应批处理
        
        决策: 无效输入处理
        - 使用 Pydantic 模型验证输入，自动返回 422 错误
        - 验证失败时，BentoML 会自动返回详细的验证错误信息
        - 理由: 尽早失败(Fail Fast)原则，避免无效数据进入业务逻辑
        """
        request_id = str(uuid.uuid4())
        start_time = time.time()
        
        # 记录请求开始
        logger.info(
            "预测请求开始",
            extra={
                "request_id": request_id,
                "extra_data": {
                    "batch_size": len(input_data.samples),
                    "client_ip": ctx.request.headers.get("x-forwarded-for", "unknown")
                }
            }
        )
        
        try:
            # 记录批量大小
            batch_size = len(input_data.samples)
            BATCH_SIZE.observe(batch_size)
            
            # 执行预测
            features = input_data.to_numpy()
            predictions = self._predict_internal(features)
            
            # 计算处理时间
            processing_time = (time.time() - start_time) * 1000
            
            # 记录请求成功
            REQUEST_COUNT.labels(endpoint="predict", status="200").inc()
            REQUEST_LATENCY.labels(endpoint="predict").observe(time.time() - start_time)
            
            # 更新内存指标
            process = psutil.Process()
            MEMORY_USAGE.set(process.memory_info().rss)
            
            # 检查分布漂移
            drift_warnings = _prediction_monitor.check_drift()
            if drift_warnings:
                for warning in drift_warnings:
                    logger.warning(f"分布漂移警告: {warning}", extra={"request_id": request_id})
            
            # 记录请求完成
            logger.info(
                "预测请求完成",
                extra={
                    "request_id": request_id,
                    "extra_data": {
                        "batch_size": batch_size,
                        "processing_time_ms": processing_time,
                        "predictions": [p.class_name for p in predictions],
                        "drift_warnings": drift_warnings
                    }
                }
            )
            
            return IrisOutput(
                request_id=request_id,
                predictions=predictions,
                batch_size=batch_size,
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            # 记录请求失败
            REQUEST_COUNT.labels(endpoint="predict", status="500").inc()
            logger.error(
                f"预测请求失败: {e}",
                extra={"request_id": request_id},
                exc_info=True
            )
            raise
    
    @bentoml.api(route="/health")
    def health_check(self, ctx: ServiceContext) -> HealthStatus:
        """
        健康检查 API
        - 服务状态
        - 模型状态
        - 内存使用
        """
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        cpu_percent = process.cpu_percent()
        uptime = time.time() - _service_start_time
        
        model_loaded = self.model is not None
        model_version = self.model_metadata.get("version") if model_loaded else None
        
        # 确定状态
        status = "healthy"
        if not model_loaded:
            status = "degraded"
        if memory_mb > 1024:  # 内存超过 1GB 警告
            status = "warning"
        
        REQUEST_COUNT.labels(endpoint="health", status="200").inc()
        
        return HealthStatus(
            status=status,
            model_loaded=model_loaded,
            model_version=model_version,
            memory_usage_mb=round(memory_mb, 2),
            cpu_percent=round(cpu_percent, 2),
            uptime_seconds=round(uptime, 2)
        )
    
    @bentoml.api(route="/metrics")
    def metrics(self, ctx: ServiceContext) -> str:
        """
        Prometheus 指标端点
        修复: 正确生成 Prometheus 格式的指标
        """
        REQUEST_COUNT.labels(endpoint="metrics", status="200").inc()
        return generate_latest().decode("utf-8")
    
    @bentoml.api(route="/monitoring/stats")
    def monitoring_stats(self, ctx: ServiceContext) -> Dict[str, Any]:
        """获取监控统计信息"""
        return {
            "prediction_stats": _prediction_monitor.get_stats(),
            "drift_warnings": _prediction_monitor.check_drift()
        }
