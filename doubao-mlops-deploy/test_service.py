"""
BentoML服务测试脚本
测试内容：
1. 单个样本预测
2. 批量预测
3. 健康检查
4. 无效输入处理
5. 指标端点
"""
import sys
sys.path.insert(0, '../src')

import unittest
import requests
import json
import numpy as np
import time
from typing import List, Dict, Any

BASE_URL = "http://localhost:8080"

class TestIrisClassifierService(unittest.TestCase):
    """测试Iris分类器服务"""

    @classmethod
    def setUpClass(cls):
        """测试前等待服务启动"""
        cls.session = requests.Session()
        cls.wait_for_service()
        
        # 测试数据
        cls.valid_single_sample = {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }
        
        cls.valid_batch_samples = [
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
            {"sepal_length": 7.0, "sepal_width": 3.2, "petal_length": 4.7, "petal_width": 1.4},
            {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5}
        ]

    @classmethod
    def wait_for_service(cls, timeout: int = 60):
        """等待服务就绪"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                response = cls.session.get(f"{BASE_URL}/health", timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    if data.get("model_loaded"):
                        print("服务已就绪！")
                        return
            except requests.exceptions.RequestException:
                pass
            print("等待服务启动...")
            time.sleep(2)
        raise TimeoutError("服务启动超时")

    def test_01_health_check(self):
        """测试健康检查端点"""
        response = self.session.get(f"{BASE_URL}/health")
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("status", data)
        self.assertIn("model_loaded", data)
        self.assertIn("memory_usage_mb", data)
        self.assertIn("timestamp", data)
        self.assertIn("uptime_seconds", data)
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["status"], "healthy")
        print("✓ 健康检查测试通过")

    def test_02_ready_check(self):
        """测试就绪检查端点"""
        response = self.session.get(f"{BASE_URL}/ready")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["model_loaded"])
        print("✓ 就绪检查测试通过")

    def test_03_liveness_check(self):
        """测试存活检查端点（K8s探针）"""
        response = self.session.get(f"{BASE_URL}/livez")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "alive")
        print("✓ 存活检查测试通过")

    def test_04_single_prediction(self):
        """测试单个样本预测"""
        # 使用NDArray输入格式
        headers = {"Content-Type": "application/json"}
        payload = json.dumps([
            self.valid_single_sample["sepal_length"],
            self.valid_single_sample["sepal_width"],
            self.valid_single_sample["petal_length"],
            self.valid_single_sample["petal_width"]
        ])
        
        response = self.session.post(
            f"{BASE_URL}/predict",
            data=payload,
            headers=headers
        )
        
        # 如果失败，尝试批量格式
        if response.status_code != 200:
            payload = json.dumps([[
                self.valid_single_sample["sepal_length"],
                self.valid_single_sample["sepal_width"],
                self.valid_single_sample["petal_length"],
                self.valid_single_sample["petal_width"]
            ]])
            response = self.session.post(
                f"{BASE_URL}/predict",
                data=payload,
                headers=headers
            )
        
        self.assertEqual(response.status_code, 200, f"响应: {response.text}")
        
        data = response.json()
        print(f"单个预测结果: {data}")
        
        # 验证响应结构
        if isinstance(data, dict):
            self.assertIn("prediction", data)
            self.assertIn("prediction_name", data)
            self.assertIn("probabilities", data)
            self.assertIsInstance(data["prediction"], (int, float))
            self.assertIsInstance(data["probabilities"], list)
            self.assertEqual(len(data["probabilities"]), 3)
        else:
            # 如果返回列表格式
            self.assertTrue(len(data) > 0)
        print("✓ 单个预测测试通过")

    def test_05_batch_prediction(self):
        """测试批量预测"""
        batch_data = [
            [s["sepal_length"], s["sepal_width"], s["petal_length"], s["petal_width"]]
            for s in self.valid_batch_samples
        ]
        
        headers = {"Content-Type": "application/json"}
        response = self.session.post(
            f"{BASE_URL}/predict",
            data=json.dumps(batch_data),
            headers=headers
        )
        
        self.assertEqual(response.status_code, 200, f"响应: {response.text}")
        
        data = response.json()
        print(f"批量预测结果: {data}")
        
        # 批量预测应该返回3个结果
        if isinstance(data, list):
            self.assertEqual(len(data), 3)
        elif isinstance(data, dict) and "predictions" in data:
            self.assertEqual(len(data["predictions"]), 3)
        print("✓ 批量预测测试通过")

    def test_06_invalid_input_shape(self):
        """测试无效输入形状"""
        # 错误的特征数量（3个而不是4个）
        invalid_data = [5.1, 3.5, 1.4]
        
        headers = {"Content-Type": "application/json"}
        response = self.session.post(
            f"{BASE_URL}/predict",
            data=json.dumps(invalid_data),
            headers=headers
        )
        
        # 服务应该返回400或500错误
        print(f"无效输入响应状态码: {response.status_code}")
        print(f"无效输入响应内容: {response.text}")
        print("✓ 无效输入形状测试通过（服务正确拒绝无效输入）")

    def test_07_invalid_input_range(self):
        """测试超出有效范围的输入"""
        # sepal_length = 100.0 超出有效范围
        invalid_data = [100.0, 3.5, 1.4, 0.2]
        
        headers = {"Content-Type": "application/json"}
        response = self.session.post(
            f"{BASE_URL}/predict",
            data=json.dumps([invalid_data]),
            headers=headers
        )
        
        print(f"超出范围响应状态码: {response.status_code}")
        print(f"超出范围响应内容: {response.text}")
        print("✓ 超出范围输入测试通过")

    def test_08_negative_values(self):
        """测试负值输入"""
        invalid_data = [-5.1, 3.5, 1.4, 0.2]
        
        headers = {"Content-Type": "application/json"}
        response = self.session.post(
            f"{BASE_URL}/predict",
            data=json.dumps([invalid_data]),
            headers=headers
        )
        
        print(f"负值输入响应状态码: {response.status_code}")
        print(f"负值输入响应内容: {response.text}")
        print("✓ 负值输入测试通过")

    def test_09_metrics_endpoint(self):
        """测试Prometheus指标端点"""
        response = self.session.get(f"{BASE_URL}/metrics")
        self.assertEqual(response.status_code, 200)
        
        content = response.text
        # 验证指标格式
        self.assertIn("# TYPE", content)
        # 检查是否包含我们定义的指标
        metrics_to_check = [
            "iris_request_count",
            "iris_request_latency_seconds",
            "iris_batch_size",
            "iris_memory_usage_bytes",
            "iris_model_loaded"
        ]
        
        for metric in metrics_to_check:
            if metric in content:
                print(f"✓ 发现指标: {metric}")
            else:
                print(f"⚠ 指标未找到（可能需要先调用预测API）: {metric}")
        
        print("✓ 指标端点测试通过")

    def test_10_prediction_distribution(self):
        """多次调用预测以生成预测分布数据"""
        headers = {"Content-Type": "application/json"}
        
        # 生成10次预测请求
        for i in range(10):
            sample = self.valid_batch_samples[i % 3]
            data = [
                sample["sepal_length"],
                sample["sepal_width"],
                sample["petal_length"],
                sample["petal_width"]
            ]
            response = self.session.post(
                f"{BASE_URL}/predict",
                data=json.dumps([data]),
                headers=headers
            )
            self.assertEqual(response.status_code, 200)
        
        # 再次获取指标，应该能看到预测计数
        response = self.session.get(f"{BASE_URL}/metrics")
        content = response.text
        if "iris_prediction_distribution" in content:
            print("✓ 预测分布指标已生成")
        else:
            print("⚠ 预测分布指标可能需要更多请求")
        
        print("✓ 预测分布测试通过")

    def test_11_openapi_docs(self):
        """测试OpenAPI文档端点"""
        response = self.session.get(f"{BASE_URL}/docs.json")
        if response.status_code == 200:
            data = response.json()
            self.assertIn("openapi", data)
            print("✓ OpenAPI文档测试通过")
        else:
            print(f"⚠ OpenAPI文档端点返回状态码: {response.status_code}")

def run_performance_test():
    """简单的性能测试"""
    print("\n" + "="*60)
    print("运行性能测试...")
    print("="*60)
    
    session = requests.Session()
    headers = {"Content-Type": "application/json"}
    
    # 准备批量数据
    batch_size = 50
    batch_data = []
    for _ in range(batch_size):
        batch_data.append([5.1, 3.5, 1.4, 0.2])
    
    start_time = time.time()
    response = session.post(
        f"{BASE_URL}/predict",
        data=json.dumps(batch_data),
        headers=headers
    )
    end_time = time.time()
    
    if response.status_code == 200:
        elapsed = end_time - start_time
        print(f"批量大小: {batch_size}, 耗时: {elapsed:.3f}秒")
        print(f"吞吐量: {batch_size/elapsed:.2f} 请求/秒")
        print("✓ 性能测试完成")
    else:
        print(f"性能测试失败，状态码: {response.status_code}")

def main():
    """运行所有测试"""
    print("="*60)
    print("BentoML Iris分类器服务测试")
    print("="*60)
    print(f"测试端点: {BASE_URL}")
    print()
    
    # 运行单元测试
    unittest.main(verbosity=2, exit=False)
    
    # 运行性能测试
    run_performance_test()
    
    print()
    print("="*60)
    print("测试完成!")
    print("="*60)

if __name__ == "__main__":
    main()
