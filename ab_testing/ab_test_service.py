"""
ab_test_service.py - TensorFlow多模型A/B测试服务

核心功能：
1. 加载两个MNIST模型(MLP和CNN)
2. 实现A/B分流策略：加权随机、特征路由、全量切换
3. Prometheus指标监控
4. 结构化JSON日志
5. 输入验证
"""

import bentoml
import numpy as np
import threading
import json
import time
import logging
from typing import Dict, Any, List, Optional, Union
from pydantic import BaseModel, Field, validator
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.requests import Request
from starlette.responses import Response
import hashlib

# 配置JSON结构化日志
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if hasattr(record, "request_id"):
            log_data["request_id"] = record.request_id
        if hasattr(record, "model_version"):
            log_data["model_version"] = record.model_version
        if hasattr(record, "prediction"):
            log_data["prediction"] = record.prediction
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data, ensure_ascii=False)

# 设置日志
logger = logging.getLogger("bentoml.ab_test")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)

# Prometheus指标定义
AB_REQUESTS_TOTAL = Counter(
    "ab_requests_total", 
    "Total number of A/B test requests",
    ["model_version", "endpoint"]
)

AB_PREDICTIONS_TOTAL = Counter(
    "ab_predictions_total", 
    "Total number of predictions by model",
    ["model_version", "digit"]
)

AB_PREDICTION_DURATION = Histogram(
    "ab_prediction_duration_seconds", 
    "Prediction duration in seconds",
    ["model_version"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0]
)

AB_CONFIG_WEIGHT_A = Gauge(
    "ab_config_weight_a", 
    "Current weight for Model A"
)

AB_CONFIG_WEIGHT_B = Gauge(
    "ab_config_weight_b", 
    "Current weight for Model B"
)

AB_CONFIG_ROUTING_STRATEGY = Gauge(
    "ab_config_routing_strategy", 
    "Current routing strategy: 0=weighted, 1=feature, 2=all_a, 3=all_b"
)

# 输入验证模型
class PredictRequest(BaseModel):
    instances: Union[List[List[float]], List[List[List[float]]]] = Field(
        ..., 
        description="输入图像数据，支持批量预测"
    )
    user_id: Optional[str] = Field(None, description="用户ID，用于特征路由")
    
    @validator("instances")
    def check_instances_shape(cls, v):
        if not v:
            raise ValueError("instances不能为空")
        
        first_item = v[0]
        
        # 检查是否是展平的向量(784)或2D图像(28x28)
        if isinstance(first_item, list):
            if len(first_item) == 784:
                # MLP输入格式
                for item in v:
                    if len(item) != 784:
                        raise ValueError("所有输入向量长度必须为784")
                    # 检查像素值范围[0, 1]
                    for pixel in item:
                        if not (0 <= pixel <= 1):
                            raise ValueError("像素值必须在[0, 1]范围内")
            elif len(first_item) == 28:
                # CNN输入格式
                for item in v:
                    if len(item) != 28:
                        raise ValueError("图像高度必须为28")
                    for row in item:
                        if not isinstance(row, list) or len(row) != 28:
                            raise ValueError("图像宽度必须为28")
            else:
                raise ValueError(f"不支持的输入形状: {len(first_item)}，期望784或28x28")
        return v

# A/B测试配置
class ABConfig:
    def __init__(self):
        self._lock = threading.RLock()
        # 默认配置: 50% A, 50% B
        self._weight_a = 50
        self._weight_b = 50
        self._routing_strategy = "weighted"  # weighted, feature, all_a, all_b
        self._feature_routing_key = "user_id"  # 用于特征路由的键
        self._update_metrics()
    
    def _update_metrics(self):
        """更新Prometheus指标"""
        AB_CONFIG_WEIGHT_A.set(self._weight_a)
        AB_CONFIG_WEIGHT_B.set(self._weight_b)
        strategy_map = {"weighted": 0, "feature": 1, "all_a": 2, "all_b": 3}
        AB_CONFIG_ROUTING_STRATEGY.set(strategy_map.get(self._routing_strategy, 0))
    
    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "weight_a": self._weight_a,
                "weight_b": self._weight_b,
                "routing_strategy": self._routing_strategy,
                "feature_routing_key": self._feature_routing_key
            }
    
    def update_config(self, new_config: Dict[str, Any]) -> bool:
        with self._lock:
            if "weight_a" in new_config and "weight_b" in new_config:
                wa = new_config["weight_a"]
                wb = new_config["weight_b"]
                if wa < 0 or wb < 0 or (wa + wb) <= 0:
                    raise ValueError("权重必须为正且和大于0")
                self._weight_a = wa
                self._weight_b = wb
            
            if "routing_strategy" in new_config:
                strategy = new_config["routing_strategy"]
                if strategy not in ["weighted", "feature", "all_a", "all_b"]:
                    raise ValueError("无效的路由策略")
                self._routing_strategy = strategy
            
            if "feature_routing_key" in new_config:
                self._feature_routing_key = new_config["feature_routing_key"]
            
            self._update_metrics()
            return True
    
    def select_model(self, user_id: Optional[str] = None) -> str:
        """根据配置选择模型"""
        with self._lock:
            strategy = self._routing_strategy
            weight_a = self._weight_a
            weight_b = self._weight_b
        
        if strategy == "all_a":
            return "model_a"
        elif strategy == "all_b":
            return "model_b"
        elif strategy == "feature" and user_id:
            # 基于user_id的哈希路由
            hash_val = hashlib.md5(user_id.encode()).hexdigest()
            hash_int = int(hash_val, 16)
            total_weight = weight_a + weight_b
            if (hash_int % total_weight) < weight_a:
                return "model_a"
            else:
                return "model_b"
        else:
            # 加权随机路由
            total_weight = weight_a + weight_b
            threshold = weight_a
            import random
            rand_val = random.uniform(0, total_weight)
            if rand_val < threshold:
                return "model_a"
            else:
                return "model_b"

# 全局A/B配置
ab_config = ABConfig()

# 加载模型Runner
mnist_model_a_runner = bentoml.tensorflow.get("mnist_model_a:latest").to_runner()
mnist_model_b_runner = bentoml.tensorflow.get("mnist_model_b:latest").to_runner()

@bentoml.service(
    resources={"cpu": "2"},
    workers=1
)
class ABTestService:
    def __init__(self):
        self.model_a = mnist_model_a_runner
        self.model_b = mnist_model_b_runner
        logger.info("A/B测试服务初始化完成")
    
    def _preprocess_input(self, instances: List[Any], model_type: str) -> np.ndarray:
        """预处理输入数据"""
        arr = np.array(instances, dtype=np.float32)
        
        if model_type == "model_a":
            # MLP需要展平为 (batch_size, 784)
            if arr.ndim == 3:  # (batch, 28, 28)
                arr = arr.reshape(arr.shape[0], -1)
            elif arr.ndim == 2 and arr.shape[1] == 784:
                pass  # 已经是正确的形状
        else:  # model_b (CNN)
            # CNN需要 (batch, 28, 28, 1)
            if arr.ndim == 2:  # (batch, 784)
                arr = arr.reshape(-1, 28, 28, 1)
            elif arr.ndim == 3:  # (batch, 28, 28)
                arr = arr[..., np.newaxis]
        
        return arr
    
    def _predict_with_model(self, model_runner, instances: np.ndarray, model_version: str) -> List[int]:
        """使用指定模型进行预测"""
        start_time = time.time()
        
        try:
            # 使用Runner进行预测
            result = model_runner.run(instances)
            predictions = np.argmax(result, axis=1).tolist()
            
            # 更新指标
            AB_REQUESTS_TOTAL.labels(model_version=model_version, endpoint="/predict").inc()
            for pred in predictions:
                AB_PREDICTIONS_TOTAL.labels(model_version=model_version, digit=str(pred)).inc()
            
            # 记录日志
            log_record = logging.LogRecord(
                "bentoml.ab_test", logging.INFO, "", 0, 
                f"Prediction completed by {model_version}",
                [], None
            )
            log_record.model_version = model_version
            log_record.prediction = predictions
            logger.handle(log_record)
            
            return predictions
        except Exception as e:
            logger.error(f"Model {model_version} prediction error: {str(e)}")
            raise
        finally:
            duration = time.time() - start_time
            AB_PREDICTION_DURATION.labels(model_version=model_version).observe(duration)
    
    @bentoml.api
    def predict(self, ctx: bentoml.Context, req: PredictRequest) -> Dict[str, Any]:
        """A/B测试预测端点 - 自动选择模型"""
        # 选择模型
        selected_model = ab_config.select_model(req.user_id)
        
        # 预处理输入
        if selected_model == "model_a":
            processed_input = self._preprocess_input(req.instances, "model_a")
            predictions = self._predict_with_model(self.model_a, processed_input, "model_a")
        else:
            processed_input = self._preprocess_input(req.instances, "model_b")
            predictions = self._predict_with_model(self.model_b, processed_input, "model_b")
        
        return {
            "predictions": predictions,
            "model_version": selected_model,
            "ab_config": ab_config.get_config()
        }
    
    @bentoml.api
    def predict_model_a(self, ctx: bentoml.Context, req: PredictRequest) -> Dict[str, Any]:
        """直接调用Model A进行预测"""
        processed_input = self._preprocess_input(req.instances, "model_a")
        predictions = self._predict_with_model(self.model_a, processed_input, "model_a")
        
        return {
            "predictions": predictions,
            "model_version": "model_a"
        }
    
    @bentoml.api
    def predict_model_b(self, ctx: bentoml.Context, req: PredictRequest) -> Dict[str, Any]:
        """直接调用Model B进行预测"""
        processed_input = self._preprocess_input(req.instances, "model_b")
        predictions = self._predict_with_model(self.model_b, processed_input, "model_b")
        
        return {
            "predictions": predictions,
            "model_version": "model_b"
        }
    
    @bentoml.api
    def get_ab_config(self, ctx: bentoml.Context) -> Dict[str, Any]:
        """获取当前A/B测试配置"""
        return {
            "config": ab_config.get_config(),
            "status": "success"
        }
    
    @bentoml.api
    def update_ab_config(self, ctx: bentoml.Context, new_config: Dict[str, Any]) -> Dict[str, Any]:
        """更新A/B测试配置"""
        try:
            ab_config.update_config(new_config)
            logger.info(f"A/B配置已更新: {ab_config.get_config()}")
            return {
                "config": ab_config.get_config(),
                "status": "success",
                "message": "配置更新成功"
            }
        except ValueError as e:
            ctx.response.status_code = 400
            return {
                "status": "error",
                "message": str(e)
            }
    
    @bentoml.api
    def health(self, ctx: bentoml.Context) -> Dict[str, Any]:
        """健康检查端点"""
        return {
            "status": "healthy",
            "service": "ab_test_service",
            "timestamp": time.time(),
            "ab_config": ab_config.get_config(),
            "models": {
                "model_a": "available" if self.model_a else "unavailable",
                "model_b": "available" if self.model_b else "unavailable"
            }
        }

# Prometheus指标端点
@bentoml.asgi_app
def metrics_app():
    from starlette.applications import Starlette
    from starlette.routing import Route
    
    async def metrics_endpoint(request: Request):
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
    
    return Starlette(routes=[
        Route("/ab/metrics", metrics_endpoint),
    ])