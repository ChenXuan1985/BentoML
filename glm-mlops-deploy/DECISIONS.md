# 技术决策文档

本文档记录了在构建 BentoML Scikit-Learn 模型部署流水线过程中所做的所有技术决策及其理由。

---

## 1. 模型保存方法

### 问题
有人使用 `bentoml.models.save()` 失败。

### 决策
使用 `bentoml.sklearn.save_model()` 保存 Scikit-Learn 模型。

### 理由
- `bentoml.models.save()` 是一个通用方法，不适用于特定框架的模型
- BentoML 为每个框架提供了专门的保存方法：
  - `bentoml.sklearn.save_model()` - Scikit-Learn 模型
  - `bentoml.pytorch.save_model()` - PyTorch 模型
  - `bentoml.tensorflow.save_model()` - TensorFlow 模型
- 专用方法会自动处理：
  - 模型序列化（使用 joblib）
  - 依赖版本记录
  - 默认签名设置
  - 模型上下文信息

### 代码示例
```python
# 错误方式
bentoml.models.save("my_model", model)  # 不存在此方法

# 正确方式
bentoml.sklearn.save_model(
    "iris_classifier",
    model,
    signatures={"predict": {"batchable": True}},
    metadata={"accuracy": 0.95}
)
```

---

## 2. Python 版本选择

### 决策
选择 **Python 3.11**

### 理由
| 版本 | 优点 | 缺点 |
|------|------|------|
| 3.9 | 稳定，广泛支持 | 性能较低，缺少新特性 |
| 3.10 | 模式匹配，更好的错误消息 | 性能改进有限 |
| **3.11** | **性能提升 10-60%，更好的错误消息，异常组** | 相对较新 |

选择 3.11 的原因：
1. **性能优势**：Python 3.11 相比 3.10 有显著的性能提升，对于推理服务尤其重要
2. **成熟度**：Python 3.11 已发布较长时间，生态系统支持良好
3. **BentoML 支持**：BentoML 官方支持 Python 3.9-3.12
4. **生产就绪**：已被广泛用于生产环境

---

## 3. 无效输入处理策略

### 决策
返回 **HTTP 422 (Unprocessable Entity)** 错误，并提供详细的验证错误信息。

### 理由
1. **REST 最佳实践**：422 是处理验证错误的标准状态码
2. **客户端友好**：客户端可以区分"资源不存在"(404)和"输入无效"(422)
3. **调试便利**：Pydantic 自动生成详细的错误消息，帮助定位问题
4. **一致性**：与 FastAPI/Starlette 的默认行为一致

### 验证规则
```python
class IrisInput(BaseModel):
    sepal_length: float = Field(..., ge=0.0, le=20.0)  # 非负，最大20
    sepal_width: float = Field(..., ge=0.0, le=20.0)
    petal_length: float = Field(..., ge=0.0, le=20.0)
    petal_width: float = Field(..., ge=0.0, le=20.0)

    @field_validator("sepal_length", "sepal_width", "petal_length", "petal_width")
    def validate_not_nan(cls, v):
        if np.isnan(v) or np.isinf(v):
            raise ValueError("Value cannot be NaN or Infinity")
        return v
```

### 错误响应示例
```json
{
  "detail": [
    {
      "loc": ["body", "samples", 0, "sepal_length"],
      "msg": "Input should be greater than or equal to 0",
      "type": "greater_than_equal"
    }
  ]
}
```

---

## 4. Prometheus 指标实现

### 问题
Prometheus 指标 API 误用。

### 决策
直接使用 `prometheus_client` 库，而非已弃用的 `bentoml.metrics`。

### 理由
1. **弃用警告**：`bentoml.metrics` 模块已被标记为弃用
2. **直接控制**：使用原生 `prometheus_client` 提供更精细的控制
3. **多进程支持**：BentoML 的 `PrometheusClient` 封装已处理多进程模式

### 正确实现
```python
import prometheus_client

# 请求计数器
request_counter = prometheus_client.Counter(
    name="iris_classifier_predictions_total",
    documentation="Total number of predictions",
    labelnames=["endpoint", "status", "batch_size_category"],
)

# 延迟直方图（使用 Histogram 而非 Summary）
latency_histogram = prometheus_client.Histogram(
    name="iris_classifier_prediction_latency_seconds",
    documentation="Prediction latency in seconds",
    labelnames=["endpoint", "batch_size_category"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)

# 批量大小统计
batch_size_histogram = prometheus_client.Histogram(
    name="iris_classifier_batch_size",
    documentation="Distribution of batch sizes",
    labelnames=["endpoint"],
    buckets=[1, 2, 5, 10, 20, 50, 100, 200, 500, 1000],
)
```

### 为什么使用 Histogram 而非 Summary
- **Histogram**：支持聚合，适合多实例部署
- **Summary**：不支持聚合，仅适合单实例

---

## 5. 自适应批处理配置

### 决策
启用批处理，配置如下：
- `max_batch_size: 100`
- `max_latency_ms: 100`

### 理由
1. **吞吐量优化**：批量推理比单次推理效率更高
2. **延迟控制**：100ms 最大延迟对用户体验影响较小
3. **资源利用**：减少模型调用开销，提高 GPU/CPU 利用率

### 配置
```python
@bentoml.api(batchable=True, max_batch_size=100, max_latency_ms=100)
def predict(self, input_data: List[IrisInput]) -> List[PredictionResult]:
    ...
```

---

## 6. 日志策略

### 决策
- 服务日志：INFO 级别
- 预测日志：DEBUG 级别
- 格式：JSON 结构化日志

### 理由
1. **生产环境友好**：INFO 级别避免过多日志
2. **调试支持**：DEBUG 级别记录详细预测信息
3. **可观测性**：JSON 格式便于日志聚合和分析

### 日志字段
```json
{
  "timestamp": "2024-01-15T10:30:00.000000",
  "level": "DEBUG",
  "logger": "iris_classifier.prediction",
  "message": "Prediction completed",
  "request_id": "abc12345",
  "data": {
    "batch_size": 10,
    "latency_ms": 5.23,
    "input_stats": {
      "sepal_length_mean": 5.1,
      "sepal_width_mean": 3.5
    },
    "prediction_distribution": {"0": 3, "1": 4, "2": 3}
  }
}
```

---

## 7. 预测分布监控

### 决策
实现滑动窗口监控，当预测分布偏离预期超过 20% 时发出警告。

### 理由
1. **数据漂移检测**：及时发现输入数据分布变化
2. **模型健康监控**：异常预测分布可能表明模型问题
3. **轻量级实现**：滑动窗口避免存储所有历史数据

### 实现细节
```python
class PredictionMonitor:
    def __init__(self):
        self.expected_distribution = {0: 0.33, 1: 0.34, 2: 0.33}
        self.prediction_history = []
        self.window_size = 100
        self.drift_threshold = 0.20

    def _check_drift(self):
        for class_id, expected_ratio in self.expected_distribution.items():
            actual_ratio = counter.get(class_id, 0) / total
            deviation = abs(actual_ratio - expected_ratio)
            if deviation > self.drift_threshold:
                logger.warning("prediction_drift_detected", ...)
```

---

## 8. 端口配置

### 决策
使用端口 **8080**

### 理由
1. **常见选择**：8080 是 HTTP 服务的标准替代端口
2. **避免冲突**：不与系统服务端口冲突
3. **云友好**：大多数云平台和负载均衡器默认支持

---

## 9. 健康检查设计

### 决策
实现多维度健康检查：
- `/health` - 完整健康状态
- `/livez` - 存活探针
- `/readyz` - 就绪探针

### 返回信息
```json
{
  "status": "healthy",
  "service_name": "iris_classifier",
  "model_loaded": true,
  "model_tag": "iris_classifier:abc123",
  "memory_usage_mb": 45.2,
  "memory_percent": 1.2,
  "cpu_percent": 0.5,
  "timestamp": "2024-01-15T10:30:00.000000"
}
```

### 理由
1. **Kubernetes 兼容**：支持标准探针配置
2. **诊断信息**：包含内存和 CPU 使用情况
3. **模型状态**：确认模型已正确加载

---

## 10. 依赖版本一致性

### 决策
在 `requirements.txt` 中使用最低版本约束。

### 依赖列表
```
scikit-learn>=1.3.0
numpy>=1.24.0
pydantic>=2.0.0
prometheus-client>=0.17.0
psutil>=5.9.0
```

### 理由
1. **兼容性**：确保最低功能可用
2. **安全性**：允许安全更新
3. **灵活性**：适应不同部署环境

---

## 11. 批处理 API 输入格式

### 问题
BentoML 批处理 API 要求特定输入格式。

### 决策
使用命名参数格式：`{"input_data": [...]}` 而非直接数组格式 `[...]`。

### 理由
1. **BentoML 要求**：批处理 API 只接受一个参数，必须使用命名参数
2. **类型安全**：Pydantic 需要对象格式进行验证，不支持根数组
3. **清晰性**：命名参数使 API 更明确

### API 格式对比
```json
// 错误格式（不支持）
[
  {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
]

// 正确格式（批处理）
{
  "input_data": [
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
  ]
}

// 单个预测（predict_single API）
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

### 提供两种 API
- `/predict` - 批处理 API，支持自适应批处理
- `/predict_single` - 单样本 API，使用独立参数
