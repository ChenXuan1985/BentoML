# TensorFlow 多模型 A/B 测试系统 - 技术决策记录

## 决策概述
本文档记录了基于TensorFlow和BentoML构建多模型A/B测试系统的关键技术决策。

---

## 决策 1: 模型保存方式选择 `bentoml.tensorflow.save_model()`

**背景**: BentoML支持多种模型保存方式，包括通用的`bentoml.models.save()`和框架特定的保存方法。

**决策**: 必须使用`bentoml.tensorflow.save_model()`而非通用的`bentoml.models.save()`。

**理由**:
1. `bentoml.tensorflow.save_model()`使用TensorFlow原生的SavedModel格式，确保模型完整性和兼容性
2. 自动处理TensorFlow的签名(signatures)配置，支持推理时的类型检查
3. 提供专门的TensorFlow Runnable实现，优化GPU/CPU设备分配
4. 支持tf.function装饰的方法，实现计算图优化
5. 通用`bentoml.models.save()`无法正确处理TensorFlow的计算图和签名

**陷阱规避**: 使用通用保存方法会导致模型加载失败或推理性能下降。

---

## 决策 2: Prometheus指标使用 `prometheus_client` 直接调用

**背景**: BentoML曾提供`bentoml.metrics`作为Prometheus指标的封装，但该模块已弃用。

**决策**: 直接使用`prometheus_client`库定义和操作指标。

**理由**:
1. `bentoml.metrics`已被标记为弃用，仅作为`prometheus_client`的别名
2. 直接使用`prometheus_client`获得完整的API支持和最新功能
3. 避免中间层可能带来的版本兼容性问题
4. 支持多进程模式下的指标聚合
5. 官方文档明确推荐直接使用`prometheus_client`

**代码示例**:
```python
from prometheus_client import Counter, Histogram, Gauge

request_counter = Counter(
    'ab_test_requests_total',
    'Total A/B test requests',
    ['model', 'strategy', 'status']
)
```

---

## 决策 3: 模型架构设计 - 速度模型 vs 准确率模型

**背景**: 需要两个性能差异显著的模型用于A/B测试演示。

**决策**:
- **Model A (速度优化)**: 轻量级CNN，参数量<50万，推理延迟<5ms
- **Model B (准确率优化)**: 深层CNN + Dropout，参数量>200万，准确率>99.5%

**Model A 架构**:
```python
- Conv2D(32, 3x3) + MaxPool2D
- Conv2D(64, 3x3) + MaxPool2D  
- Flatten + Dense(64) + Dense(10)
- 总参数: ~450,000
```

**Model B 架构**:
```python
- Conv2D(64, 3x3) + BatchNorm + MaxPool2D + Dropout(0.25)
- Conv2D(128, 3x3) + BatchNorm + MaxPool2D + Dropout(0.25)
- Conv2D(256, 3x3) + BatchNorm + MaxPool2D + Dropout(0.25)
- Flatten + Dense(512) + BatchNorm + Dropout(0.5) + Dense(10)
- 总参数: ~2,100,000
```

**理由**: 显著的架构差异确保A/B测试结果具有统计学意义。

---

## 决策 4: A/B分流策略实现

**背景**: 需要支持多种分流策略以适应不同业务场景。

**决策**: 实现四种分流策略，通过策略模式解耦。

**策略实现**:
1. **加权随机 (weighted_random)**: 基于配置权重随机选择模型
2. **特征路由 (feature_hash)**: 基于用户ID哈希的一致性路由
3. **时间窗口 (time_window)**: 每10分钟轮流切换模型
4. **全量切换 (full_switch)**: 100%流量到指定模型

**设计模式**:
```python
class RoutingStrategy(Protocol):
    def select_model(self, config: ABConfig, user_id: str | None) -> str: ...

class WeightedRandomStrategy(RoutingStrategy): ...
class FeatureHashStrategy(RoutingStrategy): ...
class TimeWindowStrategy(RoutingStrategy): ...
class FullSwitchStrategy(RoutingStrategy): ...
```

---

## 决策 5: 动态配置热更新机制

**背景**: 生产环境需要在不重启服务的情况下更新A/B配置。

**决策**: 使用线程安全的配置管理器，支持原子性配置切换。

**实现方案**:
```python
class ABConfigManager:
    def __init__(self):
        self._config = ABConfig()
        self._config_history: list[ABConfig] = []
        self._lock = threading.RLock()
    
    def update_config(self, new_config: ABConfig) -> None:
        with self._lock:
            self._config_history.append(self._config)
            self._config = new_config
```

**关键特性**:
- 使用RLock保证线程安全
- 保留配置历史支持回滚
- 配置验证在更新前执行

---

## 决策 6: 输入数据格式兼容性处理

**背景**: MNIST数据可能以不同格式输入。

**决策**: 支持(batch, 28, 28, 1)和(batch, 784)两种输入格式，自动归一化。

**实现**:
```python
def preprocess_input(data: np.ndarray) -> np.ndarray:
    if data.ndim == 2 and data.shape[1] == 784:
        data = data.reshape(-1, 28, 28, 1)
    elif data.ndim == 3:
        data = data.reshape(-1, 28, 28, 1)
    
    if data.max() > 1.0:
        data = data / 255.0
    
    return data.astype(np.float32)
```

---

## 决策 7: Prometheus指标设计 - 8个核心指标

**背景**: 需要全面的可观测性支持A/B测试分析。

**决策**: 定义8个Prometheus指标，覆盖请求、延迟、错误等维度。

**指标清单**:
| 指标名称 | 类型 | 标签 | 用途 |
|---------|------|------|------|
| `ab_request_total` | Counter | model, strategy, status | 请求计数 |
| `ab_inference_latency` | Histogram | model | 推理延迟分布 |
| `ab_prediction_confidence` | Histogram | model | 预测置信度分布 |
| `ab_model_weight` | Gauge | model | 当前模型权重 |
| `ab_config_update_total` | Counter | - | 配置更新计数 |
| `ab_error_total` | Counter | error_type | 错误计数 |
| `ab_timeout_total` | Counter | model | 超时计数 |
| `ab_model_ready` | Gauge | model | 模型就绪状态 |

---

## 决策 8: 结构化日志设计

**背景**: 需要详细的日志支持问题排查和性能分析。

**决策**: 使用JSON格式结构化日志，包含完整的请求上下文。

**日志字段**:
```json
{
    "timestamp": "2024-01-15T10:30:00Z",
    "level": "INFO",
    "request_id": "req-abc123",
    "user_id": "user-456",
    "model_selected": "model_a",
    "strategy": "weighted_random",
    "latency_ms": 3.5,
    "confidence": 0.95,
    "prediction": 7,
    "actual_model_latency": 2.8,
    "input_shape": [1, 28, 28, 1]
}
```

**错误日志增强**:
- 包含完整堆栈跟踪
- 区分错误类型(validation_error, model_error, config_error)
- 支持日志级别动态调整(环境变量`LOG_LEVEL`)

---

## 决策 9: API端点设计 - RESTful风格

**背景**: 需要清晰的API接口支持A/B测试操作。

**决策**: 设计10个RESTful端点，遵循HTTP语义。

**端点列表**:
| 端点 | 方法 | 用途 |
|------|------|------|
| `/predict` | POST | A/B分流预测 |
| `/predict/model_a` | POST | 强制使用Model A |
| `/predict/model_b` | POST | 强制使用Model B |
| `/ab/config` | GET | 获取当前配置 |
| `/ab/config` | PUT | 更新配置 |
| `/ab/metrics` | GET | 获取统计指标 |
| `/ab/rollback` | POST | 回滚到上一配置 |
| `/health` | GET | 健康检查 |
| `/health/ready` | GET | 就绪探针 |
| `/health/live` | GET | 存活探针 |

---

## 决策 10: Pydantic输入验证

**背景**: 需要严格的输入验证防止无效数据进入模型。

**决策**: 使用Pydantic定义输入模型，支持多种输入格式。

**验证规则**:
```python
class PredictRequest(BaseModel):
    data: list[list[float]]
    user_id: str | None = None
    
    @field_validator('data')
    @classmethod
    def validate_data_shape(cls, v):
        arr = np.array(v)
        if arr.ndim not in [2, 3]:
            raise ValueError('Data must be 2D or 3D')
        if arr.shape[-1] not in [1, 784, 28]:
            raise ValueError('Invalid input dimensions')
        return v
    
    @field_validator('data')
    @classmethod
    def validate_pixel_range(cls, v):
        arr = np.array(v)
        if arr.min() < 0 or arr.max() > 255:
            raise ValueError('Pixel values must be in [0, 255]')
        return v
```

---

## 决策 11: 错误处理策略

**背景**: 需要清晰的错误响应帮助客户端处理异常。

**决策**: 定义标准错误响应格式和HTTP状态码映射。

**错误响应格式**:
```python
class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str
    timestamp: str
```

**状态码映射**:
- 400: 输入验证失败 (validation_error)
- 409: 配置冲突 (config_error)
- 500: 内部错误 (internal_error)
- 503: 服务不可用 (model_not_ready)

---

## 决策 12: 模型元数据记录

**背景**: 需要在模型保存时记录性能基准数据。

**决策**: 使用`bentoml.tensorflow.save_model()`的metadata参数记录关键指标。

**元数据结构**:
```python
metadata = {
    "model_type": "speed_optimized",  # 或 "accuracy_optimized"
    "parameter_count": 450000,
    "inference_latency_ms": 3.2,
    "accuracy": 0.985,
    "framework": "tensorflow",
    "input_shape": [None, 28, 28, 1],
    "output_classes": 10,
    "training_epochs": 10,
    "dataset": "MNIST"
}
```

---

## 决策 13: TensorFlow签名配置

**背景**: 需要正确配置模型签名以支持BentoML推理。

**决策**: 使用`tf.function`装饰器定义签名，配置输入规范。

**实现**:
```python
class MNISTModel(tf.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[None, 28, 28, 1], dtype=tf.float32, name='input')
    ])
    def predict(self, input):
        return self.model(input, training=False)

bentoml.tensorflow.save_model(
    "mnist_speed_model",
    MNISTModel(keras_model),
    signatures={"predict": {"batchable": True}}
)
```

---

## 决策 14: 配置验证规则

**背景**: 配置更新需要严格验证防止无效配置。

**决策**: 实现配置验证器，检查权重总和和参数范围。

**验证规则**:
```python
@model_validator(mode='after')
def validate_weights(self):
    if self.strategy == 'weighted_random':
        total = self.model_a_weight + self.model_b_weight
        if abs(total - 100) > 0.01:
            raise ValueError('Weights must sum to 100%')
    return self

@model_validator(mode='after')
def validate_time_window(self):
    if self.strategy == 'time_window':
        if self.window_seconds < 60:
            raise ValueError('Time window must be at least 60 seconds')
    return self
```

---

## 决策 15: 测试策略设计

**背景**: 需要全面的测试覆盖确保系统可靠性。

**决策**: 设计20+测试用例，覆盖单元测试和集成测试。

**测试分类**:
1. **模型测试** (4个): 训练、保存、加载、推理
2. **分流策略测试** (6个): 四种策略+边界条件
3. **API端点测试** (5个): 各端点功能验证
4. **配置管理测试** (3个): 更新、验证、回滚
5. **指标测试** (2个): 指标注册和记录
6. **错误处理测试** (3个): 各种错误场景

---

## 决策 16: 并发安全考虑

**背景**: 多线程环境下配置更新和读取需要保证一致性。

**决策**: 使用`threading.RLock`保护共享状态，使用原子操作更新配置。

**实现要点**:
- 配置管理器使用可重入锁
- 指标操作本身是线程安全的(prometheus_client保证)
- 模型推理使用TensorFlow的线程安全Session

---

## 决策 17: 健康检查设计

**背景**: Kubernetes部署需要健康检查端点。

**决策**: 实现三级健康检查机制。

**端点设计**:
- `/health/live`: 存活探针，仅检查进程存活
- `/health/ready`: 就绪探针，检查模型加载状态
- `/health`: 综合健康检查，返回详细状态

**响应示例**:
```json
{
    "status": "healthy",
    "models": {
        "model_a": {"loaded": true, "latency_ms": 3.2},
        "model_b": {"loaded": true, "latency_ms": 8.5}
    },
    "config": {
        "strategy": "weighted_random",
        "model_a_weight": 70
    }
}
```

---

## 总结

以上17个技术决策覆盖了模型保存、指标监控、分流策略、配置管理、API设计等核心领域，确保系统满足生产环境要求。所有决策均考虑了BentoML和TensorFlow的最佳实践，并规避了已知的陷阱（如错误的模型保存方式和弃用的指标API）。
