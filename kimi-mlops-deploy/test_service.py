"""
服务测试脚本
测试内容:
- 单个预测
- 批量预测
- 健康检查
- 无效输入处理
- Prometheus 指标
"""

import sys
import time
import json
import unittest
from typing import Dict, Any

import requests


class TestIrisService(unittest.TestCase):
    """Iris 服务测试类"""
    
    BASE_URL = "http://localhost:8080"
    
    @classmethod
    def setUpClass(cls):
        """测试前检查服务是否运行"""
        max_retries = 30
        for i in range(max_retries):
            try:
                response = requests.get(f"{cls.BASE_URL}/health", timeout=5)
                if response.status_code == 200:
                    print(f"✅ 服务已就绪 ({i+1} 次尝试)")
                    return
            except requests.exceptions.ConnectionError:
                pass
            time.sleep(1)
        
        raise RuntimeError("服务未启动，请先运行: bentoml serve")
    
    def test_01_health_check(self):
        """测试健康检查端点"""
        print("\n🧪 测试健康检查...")
        
        response = requests.get(f"{self.BASE_URL}/health")
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("status", data)
        self.assertIn("model_loaded", data)
        self.assertIn("memory_usage_mb", data)
        self.assertIn("cpu_percent", data)
        self.assertIn("uptime_seconds", data)
        
        # 验证状态
        self.assertTrue(data["model_loaded"], "模型应该已加载")
        self.assertIn(data["status"], ["healthy", "degraded", "warning"])
        
        print(f"   ✅ 健康检查通过: {data['status']}")
        print(f"   📊 内存使用: {data['memory_usage_mb']:.2f} MB")
        print(f"   ⏱️ 运行时间: {data['uptime_seconds']:.2f} 秒")
    
    def test_02_single_prediction(self):
        """测试单个预测"""
        print("\n🧪 测试单个预测...")
        
        payload = {
            "samples": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }
            ]
        }
        
        response = requests.post(
            f"{self.BASE_URL}/predict",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self._validate_prediction_response(data, expected_batch_size=1)
        
        # 验证预测结果
        prediction = data["predictions"][0]
        self.assertEqual(prediction["class_name"], "setosa")  # 应该是 setosa
        self.assertGreater(prediction["confidence"], 0.9)  # 置信度应该很高
        
        print(f"   ✅ 单个预测通过")
        print(f"   🎯 预测类别: {prediction['class_name']}")
        print(f"   📈 置信度: {prediction['confidence']:.4f}")
    
    def test_03_batch_prediction(self):
        """测试批量预测"""
        print("\n🧪 测试批量预测...")
        
        # 三个不同类别的样本
        payload = {
            "samples": [
                # Setosa
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                },
                # Versicolor
                {
                    "sepal_length": 6.0,
                    "sepal_width": 2.2,
                    "petal_length": 4.0,
                    "petal_width": 1.0
                },
                # Virginica
                {
                    "sepal_length": 6.3,
                    "sepal_width": 3.3,
                    "petal_length": 6.0,
                    "petal_width": 2.5
                }
            ]
        }
        
        response = requests.post(
            f"{self.BASE_URL}/predict",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self._validate_prediction_response(data, expected_batch_size=3)
        
        # 验证三个不同的预测结果
        class_names = [p["class_name"] for p in data["predictions"]]
        expected_classes = ["setosa", "versicolor", "virginica"]
        
        for expected in expected_classes:
            self.assertIn(expected, class_names, f"应该包含类别 {expected}")
        
        print(f"   ✅ 批量预测通过")
        print(f"   🎯 预测类别: {class_names}")
        print(f"   ⏱️ 处理时间: {data['processing_time_ms']:.2f} ms")
    
    def test_04_invalid_input_validation(self):
        """测试无效输入验证"""
        print("\n🧪 测试无效输入验证...")
        
        # 测试1: 超出范围的值
        print("   📋 测试超出范围的值...")
        payload = {
            "samples": [
                {
                    "sepal_length": 15.0,  # 超出范围 (>10)
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }
            ]
        }
        
        response = requests.post(
            f"{self.BASE_URL}/predict",
            json=payload
        )
        self.assertEqual(response.status_code, 422, "应该返回 422 验证错误")
        print("   ✅ 超出范围值验证通过 (422)")
        
        # 测试2: 空样本列表
        print("   📋 测试空样本列表...")
        payload = {"samples": []}
        
        response = requests.post(
            f"{self.BASE_URL}/predict",
            json=payload
        )
        self.assertEqual(response.status_code, 422, "应该返回 422 验证错误")
        print("   ✅ 空样本列表验证通过 (422)")
        
        # 测试3: 缺少必填字段
        print("   📋 测试缺少必填字段...")
        payload = {
            "samples": [
                {
                    "sepal_length": 5.1,
                    # 缺少其他字段
                }
            ]
        }
        
        response = requests.post(
            f"{self.BASE_URL}/predict",
            json=payload
        )
        self.assertEqual(response.status_code, 422, "应该返回 422 验证错误")
        print("   ✅ 缺少字段验证通过 (422)")
        
        # 测试4: 错误的 JSON 格式
        print("   📋 测试错误的 JSON 格式...")
        response = requests.post(
            f"{self.BASE_URL}/predict",
            data="not valid json",
            headers={"Content-Type": "application/json"}
        )
        self.assertEqual(response.status_code, 400, "应该返回 400 错误")
        print("   ✅ 错误 JSON 格式验证通过 (400)")
    
    def test_05_prometheus_metrics(self):
        """测试 Prometheus 指标端点"""
        print("\n🧪 测试 Prometheus 指标...")
        
        response = requests.get(f"{self.BASE_URL}/metrics")
        self.assertEqual(response.status_code, 200)
        
        content = response.text
        
        # 验证关键指标存在
        required_metrics = [
            "iris_service_requests_total",
            "iris_service_request_duration_seconds",
            "iris_service_batch_size",
            "iris_service_predictions_by_class_total",
            "iris_service_memory_usage_bytes",
            "iris_service_info"
        ]
        
        for metric in required_metrics:
            self.assertIn(metric, content, f"应该包含指标 {metric}")
        
        print(f"   ✅ Prometheus 指标验证通过")
        
        # 打印部分指标
        for line in content.split("\n"):
            if line.startswith("iris_service_requests_total"):
                print(f"   📊 {line}")
    
    def test_06_monitoring_stats(self):
        """测试监控统计端点"""
        print("\n🧪 测试监控统计...")
        
        # 先进行一些预测
        payload = {
            "samples": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }
            ]
        }
        
        for _ in range(5):
            requests.post(f"{self.BASE_URL}/predict", json=payload)
        
        # 获取监控统计
        response = requests.get(f"{self.BASE_URL}/monitoring/stats")
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("prediction_stats", data)
        self.assertIn("drift_warnings", data)
        
        stats = data["prediction_stats"]
        self.assertIn("total", stats)
        self.assertIn("distribution", stats)
        
        print(f"   ✅ 监控统计验证通过")
        print(f"   📈 总预测数: {stats['total']}")
        print(f"   📊 分布: {stats['distribution']}")
    
    def test_07_large_batch(self):
        """测试大批量预测性能"""
        print("\n🧪 测试大批量预测...")
        
        # 生成 100 个样本
        import random
        random.seed(42)
        
        samples = []
        for _ in range(100):
            samples.append({
                "sepal_length": round(random.uniform(4.0, 8.0), 2),
                "sepal_width": round(random.uniform(2.0, 5.0), 2),
                "petal_length": round(random.uniform(1.0, 7.0), 2),
                "petal_width": round(random.uniform(0.1, 2.5), 2)
            })
        
        payload = {"samples": samples}
        
        start_time = time.time()
        response = requests.post(
            f"{self.BASE_URL}/predict",
            json=payload
        )
        elapsed = (time.time() - start_time) * 1000
        
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertEqual(len(data["predictions"]), 100)
        
        print(f"   ✅ 大批量预测通过")
        print(f"   📦 批量大小: 100")
        print(f"   ⏱️ 总耗时: {elapsed:.2f} ms")
        print(f"   ⚡ 平均每个样本: {elapsed/100:.2f} ms")
    
    def _validate_prediction_response(self, data: Dict[str, Any], expected_batch_size: int):
        """验证预测响应格式"""
        self.assertIn("request_id", data)
        self.assertIn("predictions", data)
        self.assertIn("batch_size", data)
        self.assertIn("processing_time_ms", data)
        
        self.assertEqual(data["batch_size"], expected_batch_size)
        self.assertEqual(len(data["predictions"]), expected_batch_size)
        
        # 验证每个预测结果
        for pred in data["predictions"]:
            self.assertIn("class_id", pred)
            self.assertIn("class_name", pred)
            self.assertIn("probabilities", pred)
            self.assertIn("confidence", pred)
            
            self.assertIn(pred["class_name"], ["setosa", "versicolor", "virginica"])
            self.assertGreaterEqual(pred["confidence"], 0.0)
            self.assertLessEqual(pred["confidence"], 1.0)
            
            # 验证概率总和接近 1
            prob_sum = sum(pred["probabilities"].values())
            self.assertAlmostEqual(prob_sum, 1.0, places=5)


def run_tests():
    """运行所有测试"""
    print("=" * 60)
    print("🚀 Iris 分类器服务测试")
    print("=" * 60)
    
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestIrisService)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 输出结果
    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✅ 所有测试通过!")
        return 0
    else:
        print("❌ 测试失败!")
        return 1


if __name__ == "__main__":
    sys.exit(run_tests())
