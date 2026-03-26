"""
BentoML Iris分类服务
功能：
1. 预测API：支持单个/批量预测，启用自适应批处理，输入验证
2. 健康检查：服务状态、模型状态、内存使用
3. Prometheus指标：请求计数、延迟直方图、批量统计
4. 可观测性：结构化日志、预测分布监控
"""
import sys
sys.path.insert(0, '../src')

import os
import json
import time
import uuid
import logging
import psutil
import typing as t
from datetime import datetime
from collections import Counter, defaultdict

import numpy as np
import prometheus_client
from prometheus_client import Counter, Histogram, Gauge
from pydantic import BaseModel, Field, ValidationError

import bentoml
import bentoml.sklearn
from bentoml import api, Context, on_startup, on_shutdown
from _bentoml_sdk.io_models import IODescriptor

# 配置JSON结构化日志
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line_number": record.lineno,
        }
        if hasattr(record, "request_id"):
            log_entry["request_id"] = record.request_id
        if hasattr(record, "extra"):
            log_entry.update(record.extra)
        return json.dumps(log_entry)

# 设置日志
logger = logging.getLogger("bentoml.iris_service")
logger.setLevel(logging.INFO)

# 配置标准输出日志
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)

# Prometheus指标定义
REQUEST_COUNT = Counter(
    "iris_request_count",
    "Total number of prediction requests",
    ["endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "iris_request_latency_seconds",
    "Prediction request latency in seconds",
    ["endpoint"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0]
)

BATCH_SIZE = Histogram(
    "iris_batch_size",
    "Batch size distribution for batch predictions",
    buckets=[1, 5, 10, 20, 50, 100, 200]
)

PREDICTION_DISTRIBUTION = Counter(
    "iris_prediction_distribution",
    "Distribution of predictions by class",
    ["class_name", "class_index"]
)

MEMORY_USAGE = Gauge(
    "iris_memory_usage_bytes",
    "Current memory usage of the service"
)

MODEL_LOADED = Gauge(
    "iris_model_loaded",
    "Indicator if the model is loaded and ready"
)

# 预测分布监控 - 简单滑动窗口
class PredictionMonitor:
    def __init__(self, window_size: int = 100, warning_threshold: float = 0.2):
        self.window_size = window_size
        self.warning_threshold = warning_threshold
        self.predictions = []
        self.baseline = None  # 基准分布
        
    def add_prediction(self, pred: int):
        self.predictions.append(pred)
        if len(self.predictions) > self.window_size:
            self.predictions.pop(0)
        
        # 检查分布偏离
        if len(self.predictions) >= self.window_size // 2:
            self.check_distribution()
    
    def set_baseline(self, baseline: t.List[float]):
        """设置基准分布（来自训练数据）"""
        self.baseline = baseline
    
    def check_distribution(self):
        """检查当前分布是否偏离基准"""
        current_counts = Counter(self.predictions)
        total = len(self.predictions)
        current_dist = [
            current_counts.get(i, 0) / total 
            for i in range(3)  # 3类Iris
        ]
        
        if self.baseline:
            for i in range(3):
                diff = abs(current_dist[i] - self.baseline[i])
                if diff > self.warning_threshold:
                    logger.warning(
                        f"预测分布偏离警告: 类别{i} 当前={current_dist[i]:.3f}, "
                        f"基准={self.baseline[i]:.3f}, 差异={diff:.3f}"
                    )

# 输入验证模型
class IrisFeatures(BaseModel):
    sepal_length: float = Field(gt=0, lt=15, description="花萼长度 (cm)")
    sepal_width: float = Field(gt=0, lt=10, description="花萼宽度 (cm)")
    petal_length: float = Field(gt=0, lt=15, description="花瓣长度 (cm)")
    petal_width: float = Field(gt=0, lt=10, description="花瓣宽度 (cm)")
    
    def to_numpy(self) -> np.ndarray:
        return np.array([[
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width
        ]], dtype=np.float32)

class BatchIrisFeatures(BaseModel):
    instances: t.List[IrisFeatures] = Field(min_length=1, max_length=100)
    
    def to_numpy(self) -> np.ndarray:
        return np.array([
            [f.sepal_length, f.sepal_width, f.petal_length, f.petal_width]
            for f in self.instances
        ], dtype=np.float32)

# 预测响应模型
class PredictionResult(BaseModel):
    prediction: int
    prediction_name: str
    probabilities: t.List[float]

class BatchPredictionResult(BaseModel):
    predictions: t.List[int]
    prediction_names: t.List[str]
    count: int

# 健康检查响应
class HealthStatus(BaseModel):
    status: str
    model_loaded: bool
    memory_usage_mb: float
    timestamp: str
    uptime_seconds: float

@bentoml.service(
    resources={"cpu": "2", "memory": "512Mi"},
    traffic={"timeout": 30},
    workers=1
)
class IrisClassifier:
    def __init__(self):
        self.model = None
        self.metadata = None
        self.target_names = ["setosa", "versicolor", "virginica"]
        self.feature_names = [
            "sepal_length", "sepal_width", 
            "petal_length", "petal_width"
        ]
        self.start_time = time.time()
        self.prediction_monitor = PredictionMonitor(
            window_size=100,
            warning_threshold=0.2
        )
        # 设置基准分布（Iris数据集大致均衡）
        self.prediction_monitor.set_baseline([0.33, 0.33, 0.34])

    @on_startup
    def load_model(self):
        """服务启动时加载模型"""
        try:
            logger.info("正在加载模型...")
            # 正确的模型加载方式：使用bentoml.sklearn.load_model
            self.bento_model = bentoml.models.get("iris_randomforest:latest")
            self.model = bentoml.sklearn.load_model(self.bento_model)
            
            # 加载元数据
            self.metadata = self.bento_model.info.metadata
            if self.metadata and "target_names" in self.metadata:
                self.target_names = self.metadata["target_names"]
            
            MODEL_LOADED.set(1)
            logger.info(f"模型加载成功: {self.bento_model.tag}")
            logger.info(f"模型元数据: {json.dumps(self.metadata, ensure_ascii=False)}")
        except Exception as e:
            MODEL_LOADED.set(0)
            logger.error(f"模型加载失败: {str(e)}", exc_info=True)
            raise

    @on_shutdown
    def cleanup(self):
        """服务关闭时清理资源"""
        logger.info("正在清理资源...")
        self.model = None
        MODEL_LOADED.set(0)

    def _update_memory_metrics(self):
        """更新内存使用指标"""
        process = psutil.Process(os.getpid())
        memory_bytes = process.memory_info().rss
        MEMORY_USAGE.set(memory_bytes)
        return memory_bytes

    def _validate_input(self, features: np.ndarray) -> t.Tuple[bool, str]:
        """
        输入验证逻辑
        决策：对无效输入返回明确的错误信息，而不是静默修复
        理由：
        1. 机器学习模型对输入数据敏感，错误的输入范围可能导致错误的预测
        2. 明确的错误反馈帮助客户端及时发现和修复问题
        3. 符合"快速失败"设计原则，避免潜在的数据质量问题积累
        """
        if features.ndim != 2:
            return False, f"期望2维数组，实际得到{features.ndim}维"
        
        if features.shape[1] != 4:
            return False, f"期望4个特征，实际得到{features.shape[1]}个"
        
        # 特征范围验证（基于Iris数据集的统计范围）
        feature_ranges = [
            (0, 15),   # sepal_length
            (0, 10),   # sepal_width
            (0, 15),   # petal_length
            (0, 10)    # petal_width
        ]
        
        for i, (min_val, max_val) in enumerate(feature_ranges):
            column_data = features[:, i]
            if np.any(column_data < min_val) or np.any(column_data > max_val):
                return False, f"特征{i} ({self.feature_names[i]})超出有效范围[{min_val}, {max_val}]"
        
        # 检查是否有NaN或无穷大值
        if np.any(np.isnan(features)):
            return False, "输入包含NaN值"
        if np.any(np.isinf(features)):
            return False, "输入包含无穷大值"
        
        return True, "验证通过"

    @api(
        route="/predict",
        batchable=True,
        max_batch_size=100,
        max_latency_ms=1000,
    )
    async def predict(
        self, 
        ctx: Context,
        features: np.ndarray
    ) -> t.Union[PredictionResult, BatchPredictionResult]:
        """
        鸢尾花分类预测API
        支持单个样本和批量预测，启用自适应批处理
        
        Args:
            ctx: BentoML上下文对象
            features: 形状为(4,)的单个样本或(N, 4)的批量样本
        
        Returns:
            预测结果，包含类别索引、名称和概率
        """
        start_time = time.time()
        request_id = str(uuid.uuid4())
        
        # 更新内存指标
        memory_bytes = self._update_memory_metrics()
        
        # 结构化日志额外信息
        extra_log = {
            "request_id": request_id,
            "endpoint": "/predict",
            "input_shape": list(features.shape),
            "memory_usage_mb": memory_bytes / (1024 * 1024)
        }

        try:
            # 输入验证
            is_valid, validation_msg = self._validate_input(features)
            if not is_valid:
                REQUEST_COUNT.labels(endpoint="/predict", status="invalid_input").inc()
                logger.warning(
                    f"输入验证失败: {validation_msg}",
                    extra={"extra": {**extra_log, "error": validation_msg}}
                )
                raise ValueError(f"输入验证失败: {validation_msg}")

            # 记录批量大小指标
            batch_size = features.shape[0]
            BATCH_SIZE.observe(batch_size)
            extra_log["batch_size"] = batch_size

            # 执行预测
            predictions = self.model.predict(features)
            probabilities = self.model.predict_proba(features)

            # 更新预测分布监控
            for pred in predictions:
                PREDICTION_DISTRIBUTION.labels(
                    class_name=self.target_names[int(pred)],
                    class_index=int(pred)
                ).inc()
                self.prediction_monitor.add_prediction(int(pred))

            # 构造响应
            if batch_size == 1:
                result = PredictionResult(
                    prediction=int(predictions[0]),
                    prediction_name=self.target_names[int(predictions[0])],
                    probabilities=probabilities[0].tolist()
                )
            else:
                result = BatchPredictionResult(
                    predictions=predictions.tolist(),
                    prediction_names=[self.target_names[int(p)] for p in predictions],
                    count=batch_size
                )

            # 计算延迟并更新指标
            latency = time.time() - start_time
            REQUEST_LATENCY.labels(endpoint="/predict").observe(latency)
            REQUEST_COUNT.labels(endpoint="/predict", status="success").inc()

            # 预测DEBUG级别日志
            extra_log.update({
                "latency_ms": latency * 1000,
                "predictions": [self.target_names[int(p)] for p in predictions],
                "status": "success"
            })
            logger.debug(
                f"预测完成: 批量大小={batch_size}, 延迟={latency*1000:.2f}ms",
                extra={"extra": extra_log}
            )

            return result

        except ValidationError as e:
            latency = time.time() - start_time
            REQUEST_COUNT.labels(endpoint="/predict", status="validation_error").inc()
            error_msg = f"数据验证错误: {str(e)}"
            logger.error(error_msg, extra={"extra": {**extra_log, "error": str(e)}})
            raise ValueError(error_msg)
        except Exception as e:
            latency = time.time() - start_time
            REQUEST_COUNT.labels(endpoint="/predict", status="error").inc()
            error_msg = f"预测失败: {str(e)}"
            logger.error(error_msg, exc_info=True, extra={"extra": {**extra_log, "error": str(e)}})
            raise

    @api(route="/health")
    def health_check(self, ctx: Context) -> HealthStatus:
        """
        健康检查API
        返回服务状态、模型加载状态和内存使用情况
        """
        memory_bytes = self._update_memory_metrics()
        uptime = time.time() - self.start_time
        
        status = "healthy"
        model_loaded = self.model is not None
        
        if not model_loaded:
            status = "unhealthy"
        
        return HealthStatus(
            status=status,
            model_loaded=model_loaded,
            memory_usage_mb=memory_bytes / (1024 * 1024),
            timestamp=datetime.utcnow().isoformat(),
            uptime_seconds=uptime
        )

    @api(route="/ready")
    def ready_check(self, ctx: Context) -> HealthStatus:
        """就绪检查"""
        return self.health_check(ctx)

    @api(route="/livez")
    def liveness_check(self, ctx: Context) -> t.Dict[str, str]:
        """存活检查（K8s探针）"""
        return {"status": "alive", "timestamp": datetime.utcnow().isoformat()}

    @api(route="/metrics")
    def metrics(self, ctx: Context) -> str:
        """
        Prometheus指标端点
        修复：正确暴露Prometheus指标格式
        
        返回：
            Prometheus格式的指标文本
        """
        # 更新内存指标
        self._update_memory_metrics()
        
        # 生成并返回Prometheus格式的指标
        return prometheus_client.generate_latest().decode("utf-8")
