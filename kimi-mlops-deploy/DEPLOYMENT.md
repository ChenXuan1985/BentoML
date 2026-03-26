# 部署文档 (DEPLOYMENT.md)

本文档提供完整的测试和部署指南。

---

## 📋 前置要求

- Python >= 3.9
- pip
- (可选) Docker - 用于容器化部署

---

## 🚀 快速开始

### 1. 安装依赖

```bash
# 进入项目目录
cd deploy

# 安装依赖
pip install bentoml scikit-learn>=1.3.0 numpy>=1.24.0 pydantic>=2.0.0 psutil>=5.9.0 prometheus-client>=0.17.0 requests
```

### 2. 训练并保存模型

```bash
# 运行训练脚本
python train.py
```

**预期输出:**
```
🚀 开始训练 Iris 分类模型...
✅ 模型训练完成，准确率: 0.9667
📊 Top 3 特征重要性:
   - petal length (cm): 0.4521
   - petal width (cm): 0.4213
   - sepal length (cm): 0.0987

💾 模型已保存!
   - Tag: iris_classifier:xxxxx
   - Path: ~/bentoml/models/iris_classifier/xxxxx
   - 备份: deploy/model_backup.pkl

🎯 模型标签: iris_classifier:xxxxx
```

### 3. 启动服务

```bash
# 方式1: 使用 bentoml serve (推荐)
bentoml serve service:IrisClassifierService --port 8080

# 方式2: 使用 bentofile.yaml 构建
bentoml build
```

**预期输出:**
```
[INFO] [cli] Starting production HTTP BentoServer from "service:IrisClassifierService" listening on http://localhost:8080 (Press CTRL+C to quit)
[INFO] [entry_service:IrisClassifierService:1] Service IrisClassifierService initialized
```

---

## 🧪 测试服务

### 运行测试脚本

```bash
# 确保服务正在运行 (端口 8080)
# 在另一个终端运行:
python test_service.py
```

**预期输出:**
```
============================================================
🚀 Iris 分类器服务测试
============================================================
test_01_health_check (__main__.TestIrisService)
🧪 测试健康检查...
   ✅ 健康检查通过: healthy
   📊 内存使用: 45.23 MB
   ⏱️ 运行时间: 12.34 秒
...

--------------------------------------------------------
Ran 7 tests in 5.234s

OK

============================================================
✅ 所有测试通过!
============================================================
```

### 手动测试 API

#### 健康检查
```bash
curl http://localhost:8080/health
```

**响应:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "1.0.0",
  "memory_usage_mb": 45.23,
  "cpu_percent": 2.5,
  "uptime_seconds": 123.45
}
```

#### 单个预测
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
      }
    ]
  }'
```

**响应:**
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "predictions": [
    {
      "class_id": 0,
      "class_name": "setosa",
      "probabilities": {
        "setosa": 0.98,
        "versicolor": 0.015,
        "virginica": 0.005
      },
      "confidence": 0.98
    }
  ],
  "batch_size": 1,
  "processing_time_ms": 2.34
}
```

#### 批量预测
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
      {"sepal_length": 6.0, "sepal_width": 2.2, "petal_length": 4.0, "petal_width": 1.0},
      {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5}
    ]
  }'
```

#### Prometheus 指标
```bash
curl http://localhost:8080/metrics
```

**响应:**
```
# HELP iris_service_requests_total Total number of requests
# TYPE iris_service_requests_total counter
iris_service_requests_total{endpoint="predict",status="200"} 42.0
iris_service_requests_total{endpoint="health",status="200"} 15.0
...
```

#### 监控统计
```bash
curl http://localhost:8080/monitoring/stats
```

**响应:**
```json
{
  "prediction_stats": {
    "total": 100,
    "distribution": {
      "setosa": 0.35,
      "versicolor": 0.33,
      "virginica": 0.32
    }
  },
  "drift_warnings": []
}
```

---

## 🐳 Docker 部署

### 1. 构建 Bento

```bash
# 构建 Bento 包
bentoml build

# 查看构建的 Bento
bentoml list
```

### 2. 容器化

```bash
# 生成 Docker 镜像
bentoml containerize iris_classifier_service:latest

# 或使用自定义标签
bentoml containerize iris_classifier_service:latest -t my-registry/iris-classifier:v1.0.0
```

### 3. 运行容器

```bash
# 运行 Docker 容器
docker run -p 8080:8080 my-registry/iris-classifier:v1.0.0

# 后台运行
docker run -d -p 8080:8080 --name iris-service my-registry/iris-classifier:v1.0.0

# 查看日志
docker logs -f iris-service
```

### 4. Docker Compose (可选)

创建 `docker-compose.yml`:

```yaml
version: '3.8'

services:
  iris-classifier:
    image: my-registry/iris-classifier:v1.0.0
    ports:
      - "8080:8080"
    environment:
      - BENTOML_LOG_LEVEL=INFO
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    restart: unless-stopped
```

运行:
```bash
docker-compose up -d
```

---

## 📊 监控和日志

### 查看日志

```bash
# 服务日志 (JSON 格式)
bentoml serve service:IrisClassifierService 2>&1 | jq .

# 或使用 Python 解析
python -c "import sys, json; [print(json.dumps(json.loads(line), indent=2)) for line in sys.stdin]"
```

### Prometheus 集成

在 `prometheus.yml` 中添加:

```yaml
scrape_configs:
  - job_name: 'iris-classifier'
    static_configs:
      - targets: ['localhost:8080']
    metrics_path: '/metrics'
    scrape_interval: 15s
```

### Grafana 仪表板

关键指标:
- `iris_service_requests_total` - 请求速率
- `iris_service_request_duration_seconds` - 延迟分布
- `iris_service_batch_size` - 批处理大小
- `iris_service_memory_usage_bytes` - 内存使用

---

## 🔧 故障排除

### 问题1: 模型未找到

**错误:**
```
ModelNotFound: Model 'iris_classifier:latest' not found
```

**解决:**
```bash
# 重新训练模型
python train.py

# 验证模型存在
bentoml models list
```

### 问题2: 端口被占用

**错误:**
```
Address already in use: localhost:8080
```

**解决:**
```bash
# 查找占用端口的进程
lsof -i :8080  # macOS/Linux
netstat -ano | findstr :8080  # Windows

# 使用其他端口
bentoml serve service:IrisClassifierService --port 8081
```

### 问题3: 依赖冲突

**错误:**
```
ImportError: cannot import name '...' from '...'
```

**解决:**
```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 问题4: 测试失败

**错误:**
```
RuntimeError: 服务未启动
```

**解决:**
```bash
# 确保服务在运行
curl http://localhost:8080/health

# 检查日志
bentoml serve service:IrisClassifierService --debug
```

---

## 📝 常用命令

```bash
# 列出所有 Bento
bentoml list

# 列出所有模型
bentoml models list

# 删除 Bento
bentoml delete iris_classifier_service:version

# 删除模型
bentoml models delete iris_classifier:version

# 导出 Bento
bentoml export iris_classifier_service:latest ./output.bento

# 导入 Bento
bentoml import ./output.bento

# 查看 Bento 信息
bentoml get iris_classifier_service:latest

# 查看模型信息
bentoml models get iris_classifier:latest
```

---

## 🎯 生产环境建议

1. **使用反向代理**: Nginx 或 Traefik 处理 SSL 和负载均衡
2. **监控告警**: 集成 Prometheus + Grafana + Alertmanager
3. **日志收集**: 使用 ELK 或 Fluentd 收集结构化日志
4. **资源限制**: 设置 CPU/内存限制，避免资源耗尽
5. **健康检查**: 配置 Kubernetes liveness/readiness probes
6. **自动扩缩容**: 基于负载自动调整实例数

---

## 📚 参考文档

- [BentoML 文档](https://docs.bentoml.com/)
- [BentoML API 参考](https://docs.bentoml.com/en/latest/reference/index.html)
- [Prometheus 文档](https://prometheus.io/docs/)
- [scikit-learn 文档](https://scikit-learn.org/stable/)
