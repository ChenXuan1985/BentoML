# BentoML TensorFlow 多模型 A/B 测试系统 - 技术决策记录

## 1. Python 版本选择 (3.9-3.12)

**决策**: 支持 Python 3.9 至 3.12

**理由**:
- BentoML 官方要求 Python >= 3.9
- Python 3.9 提供类型提示增强（`list[str]` 等）
- Python 3.10+ 提供模式匹配、更好的错误消息
- Python 3.11+ 性能提升 10-60%
- Python 3.12 提供最新的类型系统特性
- TensorFlow 2.15+ 完全支持 Python 3.9-3.12
- 避免 Python 3.8 已停止维护（2024年10月 EOL）

## 2. A/B 测试分流策略

**决策**: 实现三层分流策略

**策略详情**:
1. **权重分配 (Weight-based)**: 按比例分配流量（如 70/30）
2. **特征路由 (Feature-based)**: 基于用户特征（如 user_id 哈希）
3. **全量切换 (All-in)**: 100% 流量切换到指定模型

**理由**:
- 权重分配适合探索性测试
- 特征路由确保用户体验一致性
- 全量切换用于紧急回滚或发布

## 3. 模型存储方案

**决策**: 使用 `bentoml.tensorflow.save_model()`

**理由**:
- 原生 TensorFlow 支持
- 自动处理模型签名和元数据
- 与 BentoML 的 Runner 系统无缝集成
- 支持模型版本管理

## 4. 多模型加载架构

**决策**: 每个模型独立 Runner

**架构**:
```
Service
├── Runner A (Model A)
└── Runner B (Model B)
```

**理由**:
- 独立扩缩容
- 隔离故障域
- 独立资源分配
- 支持不同硬件（CPU/GPU）

## 5. Prometheus 指标设计

**决策**: 使用 `prometheus_client` 原生实现

**指标类型**:
- `Counter`: 请求总数、错误数
- `Histogram`: 延迟分布
- `Gauge`: 当前 A/B 配置权重

**标签设计**:
- `model`: model_a / model_b
- `status`: success / error
- `ab_strategy`: weight / feature / all_a / all_b

**理由**:
- 原生 Prometheus 集成
- 支持 Grafana 可视化
- 低开销高性能

## 6. 日志设计

**决策**: JSON 结构化日志

**字段设计**:
```json
{
  "timestamp": "ISO8601",
  "level": "INFO",
  "message": "...",
  "model": "model_a",
  "ab_strategy": "weight",
  "latency_ms": 15.2,
  "input_shape": [1, 28, 28],
  "prediction": 5
}
```

**理由**:
- 便于日志聚合（ELK、Loki）
- 支持结构化查询
- 与可观测性栈集成

## 7. 动态配置线程安全

**决策**: 使用 `threading.Lock` + 原子更新

**实现**:
```python
self._config_lock = threading.Lock()
self._ab_config = {...}  # 原子替换
```

**理由**:
- 配置更新不阻塞请求处理
- 读取无锁，写入加锁
- 避免竞态条件

## 8. 输入验证策略

**决策**: 多层验证

**验证层**:
1. **Pydantic 模型**: 类型和形状验证
2. **值范围检查**: 0-255 像素值
3. **形状归一化**: 自动 reshape 为 (batch, 28, 28)

**理由**:
- 早期失败原则
- 防御性编程
- 清晰的错误消息

## 9. API 设计

**决策**: RESTful + 版本控制

**端点设计**:
- `POST /predict`: A/B 分流预测
- `POST /predict/model_a`: 强制模型 A
- `POST /predict/model_b`: 强制模型 B
- `GET /ab/config`: 获取配置
- `POST /ab/config`: 更新配置
- `GET /ab/metrics`: A/B 测试指标
- `GET /health`: 健康检查

**理由**:
- 清晰的资源语义
- 易于理解和测试
- 支持自动化运维

## 10. 模型差异设计

**决策**: 两个不同架构的 MNIST 模型

**Model A**: CNN (卷积神经网络)
- 2 Conv2D + MaxPool
- 128 Dense
- 预期准确率: ~99%

**Model B**: DNN (全连接网络)
- 2 Dense 层
- 预期准确率: ~97%

**理由**:
- 展示不同性能特征
- A/B 测试有意义的结果差异
- 验证分流逻辑正确性

## 11. 测试策略

**决策**: 分层测试

**测试层**:
1. **单元测试**: 分流逻辑、配置更新
2. **集成测试**: API 端点、模型加载
3. **E2E 测试**: 完整 A/B 流程

**理由**:
- 快速反馈
- 覆盖关键路径
- 自动化回归

## 12. 部署配置

**决策**: bentofile.yaml 完整配置

**配置内容**:
- 服务入口
- 依赖包
- Docker 基础镜像
- 环境变量

**理由**:
- 可重复构建
- 环境一致性
- 支持 CI/CD

## 13. 错误处理策略

**决策**: 分层错误处理

**策略**:
- 模型错误: 返回 500 + 错误计数
- 验证错误: 返回 400 + 详细消息
- 配置错误: 返回 400 + 校验失败原因

**理由**:
- 清晰的错误边界
- 便于问题定位
- 客户端友好

## 14. 性能优化

**决策**: 批处理 + 异步

**优化点**:
- `@bentoml.api(batchable=True)`: 自动批处理
- 异步客户端支持
- Runner 并发执行

**理由**:
- 提高吞吐量
- 降低延迟
- 资源高效利用

## 15. 可观测性设计

**决策**: 指标 + 日志 + 追踪

**实现**:
- Prometheus 指标暴露
- 结构化 JSON 日志
- OpenTelemetry 追踪（预留）

**理由**:
- 生产就绪
- 快速故障诊断
- 性能分析能力
