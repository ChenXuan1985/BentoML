# BentoML TensorFlow多模型A/B测试系统 - 技术决策记录

## 决策概述

本文档记录了在开发BentoML TensorFlow多模型A/B测试系统过程中所做的关键技术决策。

---

## 1. Python版本选择: Python 3.11

### 决策
选择Python 3.11作为开发版本。

### 理由
- **性能优势**: Python 3.11相比3.9/3.10有10-60%的性能提升，对于模型推理服务至关重要
- **类型提示增强**: 更好的类型错误提示，支持Self类型、Variadic Generics等新特性
- **异常处理改进**: 更详细的异常追踪信息，便于调试生产环境问题
- **兼容性**: TensorFlow 2.15+完全支持Python 3.11
- **BentoML支持**: BentoML要求Python>=3.9，3.11是经过充分测试的版本

### 替代方案
- Python 3.9: 兼容性最广，但性能较低
- Python 3.12: 最新版本，但部分依赖库可能存在兼容性问题

---

## 2. A/B分流策略设计

### 决策
实现三种分流策略：权重分配、特征路由、全量切换。

### 理由
- **权重分配**: 最常用的A/B测试方式，按比例随机分流，适合统计显著性测试
- **特征路由**: 基于用户ID、请求特征等进行一致性路由，确保同一用户始终访问同一模型
- **全量切换**: 支持快速回滚和灰度发布，适合生产环境紧急切换

### 实现细节
```python
class ABStrategy(Enum):
    WEIGHTED = "weighted"      # 权重分配
    FEATURE_BASED = "feature"  # 特征路由
    FULL_SWITCH = "full"       # 全量切换
```

---

## 3. 模型加载策略: 使用BentoModel引用

### 决策
使用`BentoModel`类引用模型，而非直接在服务中加载。

### 理由
- **延迟加载**: 模型在服务启动时按需加载，避免导入时依赖
- **版本管理**: BentoML自动管理模型版本，支持回滚
- **分布式支持**: 支持在BentoCloud环境中从远程拉取模型
- **最佳实践**: 符合BentoML官方推荐的多模型服务模式

### 代码示例
```python
from _bentoml_sdk.models import BentoModel

@bentoml.service
class ABTestService:
    model_a = BentoModel("mnist_model_a:latest")
    model_b = BentoModel("mnist_model_b:latest")
```

---

## 4. Prometheus指标设计

### 决策
使用`prometheus_client`直接定义指标，而非BentoML内置metrics模块。

### 理由
- **官方建议**: BentoML的`bentoml.metrics`模块已弃用，推荐直接使用`prometheus_client`
- **灵活性**: 可以自定义标签和维度，支持更细粒度的监控
- **兼容性**: 与BentoML内置的Prometheus端点完全兼容

### 指标定义
```python
from prometheus_client import Counter, Histogram, Gauge

# 请求计数
ab_request_total = Counter(
    'ab_request_total',
    'Total A/B test requests',
    ['model', 'strategy']
)

# 推理延迟
ab_inference_latency = Histogram(
    'ab_inference_latency_seconds',
    'Model inference latency',
    ['model']
)

# 模型权重配置
ab_model_weight = Gauge(
    'ab_model_weight',
    'Current model weight configuration',
    ['model']
)
```

---

## 5. 动态配置管理: 线程安全的配置更新

### 决策
使用`threading.RLock`保护配置更新操作。

### 理由
- **并发安全**: BentoML服务可能被多线程访问，配置更新需要原子性
- **可重入锁**: RLock允许同一线程多次获取锁，避免死锁
- **性能考虑**: 配置更新是低频操作，锁开销可忽略

### 实现模式
```python
import threading

class ABTestService:
    def __init__(self):
        self._config_lock = threading.RLock()
        self._config = ABConfig()

    def update_config(self, new_config: dict):
        with self._config_lock:
            self._config.update(new_config)
```

---

## 6. 输入验证: 形状和范围检查

### 决策
使用Pydantic模型结合NumPy进行输入验证。

### 理由
- **类型安全**: Pydantic提供自动类型转换和验证
- **形状验证**: MNIST输入必须是(28, 28)或(784,)形状
- **范围验证**: 像素值应在[0, 255]或归一化后的[0, 1]范围
- **错误信息**: 提供清晰的验证错误信息

### 验证逻辑
```python
from pydantic import field_validator

class PredictInput(IODescriptor):
    image: np.ndarray

    @field_validator('image')
    @classmethod
    def validate_image_shape(cls, v):
        if v.shape not in [(28, 28), (784,)]:
            raise ValueError(f"Invalid shape: {v.shape}, expected (28,28) or (784,)")
        return v
```

---

## 7. 模型差异化设计

### 决策
训练两个具有不同架构的MNIST模型。

### 理由
- **真实场景模拟**: A/B测试通常比较不同模型版本或架构
- **性能对比**: 可以观察不同模型在实际流量下的表现
- **验证A/B逻辑**: 确保分流策略正确工作

### 模型差异
- **Model A**: 简单CNN (2层卷积 + 全连接)
- **Model B**: 深层CNN (4层卷积 + Dropout + BatchNorm)

---

## 8. API设计: RESTful端点规划

### 决策
设计6个核心API端点。

### 端点列表
| 端点 | 方法 | 功能 |
|------|------|------|
| `/predict` | POST | A/B分流预测 |
| `/predict/model_a` | POST | 强制使用Model A |
| `/predict/model_b` | POST | 强制使用Model B |
| `/ab/config` | GET/PUT | 获取/更新A/B配置 |
| `/ab/metrics` | GET | 获取A/B统计指标 |
| `/health` | GET | 健康检查 |

### 理由
- `/predict`: 主入口，执行A/B分流逻辑
- `/predict/model_a|b`: 调试和对比测试专用
- `/ab/config`: 运行时动态调整配置
- `/ab/metrics`: 监控和决策支持
- `/health`: K8s探针支持

---

## 9. 日志设计: 结构化JSON日志

### 决策
使用Python标准库`logging`结合`python-json-logger`输出结构化日志。

### 理由
- **可解析性**: JSON格式便于ELK、Splunk等日志系统解析
- **上下文信息**: 包含请求ID、模型选择、延迟等关键信息
- **BentoML集成**: BentoML默认支持结构化日志

### 日志格式
```json
{
    "timestamp": "2024-01-15T10:30:00Z",
    "level": "INFO",
    "service": "ab_test_service",
    "request_id": "abc123",
    "model_selected": "model_a",
    "strategy": "weighted",
    "latency_ms": 15.3,
    "message": "Prediction completed"
}
```

---

## 10. 测试策略: 分层测试

### 决策
采用单元测试和集成测试相结合的策略。

### 测试覆盖
- **A/B分流测试**: 验证权重分配、特征路由正确性
- **配置更新测试**: 验证动态配置的线程安全性
- **健康检查测试**: 验证服务可用性检测
- **输入验证测试**: 验证非法输入被正确拒绝
- **指标收集测试**: 验证Prometheus指标正确记录

### 测试框架
- 使用`pytest`作为测试框架
- 使用`httpx`进行HTTP客户端测试
- 使用`unittest.mock`进行依赖模拟

---

## 11. 错误处理策略

### 决策
实现分层错误处理，区分客户端错误和服务端错误。

### 错误分类
- **400 Bad Request**: 输入验证失败
- **503 Service Unavailable**: 模型加载失败
- **500 Internal Server Error**: 推理过程中的未预期错误

### 实现方式
```python
from bentoml.exceptions import BentoMLException

class ModelLoadError(BentoMLException):
    def __init__(self, model_name: str):
        super().__init__(f"Failed to load model: {model_name}", 503)
```

---

## 12. 依赖管理

### 决策
使用`bentofile.yaml`声明依赖，而非`requirements.txt`。

### 理由
- **BentoML原生**: `bentofile.yaml`是BentoML的标准配置方式
- **环境隔离**: 自动处理Python版本和包依赖
- **Docker集成**: 构建容器镜像时自动安装依赖

### 依赖列表
```yaml
python:
  packages:
    - tensorflow>=2.15.0
    - numpy>=1.24.0
    - prometheus-client>=0.17.0
    - python-json-logger>=2.0.0
```

---

## 附录: 技术栈总结

| 组件 | 技术选型 | 版本 |
|------|----------|------|
| Python | CPython | 3.11 |
| ML框架 | TensorFlow | >=2.15.0 |
| 服务框架 | BentoML | latest |
| 监控 | Prometheus Client | >=0.17.0 |
| 日志 | python-json-logger | >=2.0.0 |
| 测试 | pytest | >=7.0.0 |
| HTTP客户端 | httpx | >=0.24.0 |
