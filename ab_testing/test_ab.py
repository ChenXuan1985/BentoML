"""
BentoML TensorFlow A/B 测试系统 - 测试套件
测试 A/B 分流、配置更新、健康检查等功能
"""

import json
import time
import random
import unittest
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests


# ============== 测试配置 ==============

BASE_URL = "http://localhost:3000"
TIMEOUT = 30


# ============== 测试工具函数 ==============

def generate_random_mnist_image():
    """生成随机 MNIST 格式的图像数据"""
    return np.random.rand(28, 28, 1).astype(float).tolist()


def generate_test_batch(batch_size: int = 1):
    """生成测试输入批次"""
    if batch_size == 1:
        return {"image": generate_random_mnist_image()}
    else:
        return {
            "image": [generate_random_mnist_image() for _ in range(batch_size)]
        }


def make_request(method: str, endpoint: str, data: Optional[dict] = None):
    """发送 HTTP 请求"""
    url = f"{BASE_URL}{endpoint}"
    try:
        if method == "GET":
            response = requests.get(url, timeout=TIMEOUT)
        elif method == "POST":
            response = requests.post(
                url,
                json=data,
                headers={"Content-Type": "application/json"},
                timeout=TIMEOUT
            )
        else:
            raise ValueError(f"不支持的 HTTP 方法: {method}")
        
        return response.status_code, response.json() if response.content else {}
    except requests.exceptions.RequestException as e:
        return -1, {"error": str(e)}


# ============== 测试类 ==============

class TestHealthCheck(unittest.TestCase):
    """健康检查测试"""
    
    def test_health_endpoint(self):
        """测试健康检查端点"""
        status, data = make_request("GET", "/health")
        
        self.assertEqual(status, 200)
        self.assertEqual(data.get("status"), "healthy")
        self.assertIn("model_a_ready", data)
        self.assertIn("model_b_ready", data)
        self.assertIn("timestamp", data)
        print(f"✓ 健康检查通过: {data}")
    
    def test_health_models_ready(self):
        """测试模型是否就绪"""
        status, data = make_request("GET", "/health")
        
        self.assertEqual(status, 200)
        self.assertTrue(data.get("model_a_ready"), "Model A 应该就绪")
        self.assertTrue(data.get("model_b_ready"), "Model B 应该就绪")
        print("✓ 两个模型都已就绪")


class TestABConfig(unittest.TestCase):
    """A/B 配置测试"""
    
    def test_get_config(self):
        """测试获取配置"""
        status, data = make_request("GET", "/ab/config")
        
        self.assertEqual(status, 200)
        self.assertIn("strategy", data)
        self.assertIn("weight_a", data)
        self.assertIn("weight_b", data)
        self.assertIn(data["strategy"], ["weight", "feature", "all_a", "all_b"])
        print(f"✓ 获取配置成功: {data}")
    
    def test_update_config_weight(self):
        """测试更新权重配置"""
        new_config = {
            "strategy": "weight",
            "weight_a": 0.7,
            "weight_b": 0.3
        }
        
        status, data = make_request("POST", "/ab/config", new_config)
        
        self.assertEqual(status, 200)
        self.assertEqual(data["strategy"], "weight")
        self.assertAlmostEqual(data["weight_a"], 0.7, places=2)
        self.assertAlmostEqual(data["weight_b"], 0.3, places=2)
        print(f"✓ 更新权重配置成功: {data}")
        
        # 恢复默认配置
        default_config = {
            "strategy": "weight",
            "weight_a": 0.5,
            "weight_b": 0.5
        }
        make_request("POST", "/ab/config", default_config)
    
    def test_update_config_feature(self):
        """测试更新特征路由配置"""
        new_config = {
            "strategy": "feature",
            "weight_a": 0.5,
            "weight_b": 0.5
        }
        
        status, data = make_request("POST", "/ab/config", new_config)
        
        self.assertEqual(status, 200)
        self.assertEqual(data["strategy"], "feature")
        print(f"✓ 更新特征路由配置成功: {data}")
        
        # 恢复
        make_request("POST", "/ab/config", {"strategy": "weight", "weight_a": 0.5, "weight_b": 0.5})
    
    def test_update_config_all_a(self):
        """测试全量切换到模型 A"""
        new_config = {
            "strategy": "all_a",
            "weight_a": 1.0,
            "weight_b": 0.0
        }
        
        status, data = make_request("POST", "/ab/config", new_config)
        self.assertEqual(status, 200)
        
        # 发送多个请求验证
        for _ in range(5):
            _, pred_data = make_request("POST", "/predict", generate_test_batch())
            self.assertEqual(pred_data.get("model_used"), "model_a")
        
        print("✓ 全量切换到模型 A 成功")
        
        # 恢复
        make_request("POST", "/ab/config", {"strategy": "weight", "weight_a": 0.5, "weight_b": 0.5})
    
    def test_update_config_all_b(self):
        """测试全量切换到模型 B"""
        new_config = {
            "strategy": "all_b",
            "weight_a": 0.0,
            "weight_b": 1.0
        }
        
        status, data = make_request("POST", "/ab/config", new_config)
        self.assertEqual(status, 200)
        
        # 发送多个请求验证
        for _ in range(5):
            _, pred_data = make_request("POST", "/predict", generate_test_batch())
            self.assertEqual(pred_data.get("model_used"), "model_b")
        
        print("✓ 全量切换到模型 B 成功")
        
        # 恢复
        make_request("POST", "/ab/config", {"strategy": "weight", "weight_a": 0.5, "weight_b": 0.5})
    
    def test_invalid_config(self):
        """测试无效配置"""
        invalid_config = {
            "strategy": "invalid_strategy",
            "weight_a": 0.5,
            "weight_b": 0.5
        }
        
        status, data = make_request("POST", "/ab/config", invalid_config)
        self.assertEqual(status, 422)  # 验证错误
        print("✓ 无效配置被拒绝")


class TestPrediction(unittest.TestCase):
    """预测功能测试"""
    
    def test_predict_basic(self):
        """测试基本预测功能"""
        test_input = generate_test_batch()
        
        status, data = make_request("POST", "/predict", test_input)
        
        self.assertEqual(status, 200)
        self.assertIn("prediction", data)
        self.assertIn("confidence", data)
        self.assertIn("model_used", data)
        self.assertIn("probabilities", data)
        self.assertIn("latency_ms", data)
        self.assertIn("strategy", data)
        
        # 验证预测值范围
        self.assertIsInstance(data["prediction"], int)
        self.assertTrue(0 <= data["prediction"] <= 9)
        
        # 验证置信度范围
        self.assertIsInstance(data["confidence"], float)
        self.assertTrue(0 <= data["confidence"] <= 1)
        
        # 验证概率分布
        self.assertEqual(len(data["probabilities"]), 10)
        self.assertAlmostEqual(sum(data["probabilities"]), 1.0, places=5)
        
        print(f"✓ 基本预测成功: 预测={data['prediction']}, 置信度={data['confidence']:.4f}, 模型={data['model_used']}")
    
    def test_predict_model_a(self):
        """测试强制使用模型 A"""
        test_input = generate_test_batch()
        
        status, data = make_request("POST", "/predict/model_a", test_input)
        
        self.assertEqual(status, 200)
        self.assertEqual(data["model_used"], "model_a")
        self.assertEqual(data["strategy"], "forced_a")
        print(f"✓ 强制模型 A 预测成功")
    
    def test_predict_model_b(self):
        """测试强制使用模型 B"""
        test_input = generate_test_batch()
        
        status, data = make_request("POST", "/predict/model_b", test_input)
        
        self.assertEqual(status, 200)
        self.assertEqual(data["model_used"], "model_b")
        self.assertEqual(data["strategy"], "forced_b")
        print(f"✓ 强制模型 B 预测成功")
    
    def test_predict_with_user_id(self):
        """测试带用户 ID 的预测（特征路由）"""
        # 设置特征路由策略
        make_request("POST", "/ab/config", {
            "strategy": "feature",
            "weight_a": 0.5,
            "weight_b": 0.5
        })
        
        # 使用相同 user_id 多次请求，应该路由到相同模型
        test_input = {
            "image": generate_random_mnist_image(),
            "user_id": "user_12345"
        }
        
        models_used = set()
        for _ in range(10):
            _, data = make_request("POST", "/predict", test_input)
            models_used.add(data.get("model_used"))
        
        # 相同 user_id 应该始终路由到同一模型
        self.assertEqual(len(models_used), 1)
        print(f"✓ 特征路由一致性测试通过: 用户 user_12345 始终路由到 {models_used.pop()}")
        
        # 恢复
        make_request("POST", "/ab/config", {"strategy": "weight", "weight_a": 0.5, "weight_b": 0.5})
    
    def test_predict_invalid_input_shape(self):
        """测试无效输入形状"""
        invalid_input = {"image": [[1, 2], [3, 4]]}  # 错误的形状
        
        status, data = make_request("POST", "/predict", invalid_input)
        
        self.assertEqual(status, 422)
        print("✓ 无效输入形状被拒绝")
    
    def test_predict_invalid_value_range(self):
        """测试无效值范围"""
        invalid_input = {"image": np.random.rand(28, 28, 1).tolist()}
        invalid_input["image"][0][0][0] = 2.0  # 超出 0-1 范围
        
        status, data = make_request("POST", "/predict", invalid_input)
        
        self.assertEqual(status, 422)
        print("✓ 无效值范围被拒绝")


class TestABRouting(unittest.TestCase):
    """A/B 分流测试"""
    
    def test_weight_distribution(self):
        """测试权重分配分布"""
        # 设置 70/30 权重
        make_request("POST", "/ab/config", {
            "strategy": "weight",
            "weight_a": 0.7,
            "weight_b": 0.3
        })
        
        # 发送大量请求
        total = 100
        model_a_count = 0
        model_b_count = 0
        
        for _ in range(total):
            _, data = make_request("POST", "/predict", generate_test_batch())
            if data.get("model_used") == "model_a":
                model_a_count += 1
            else:
                model_b_count += 1
        
        # 验证分布大致符合权重（允许 15% 误差）
        actual_a_ratio = model_a_count / total
        self.assertAlmostEqual(actual_a_ratio, 0.7, delta=0.15)
        
        print(f"✓ 权重分配测试通过: A={model_a_count}/{total} ({actual_a_ratio:.2%}), B={model_b_count}/{total}")
        
        # 恢复
        make_request("POST", "/ab/config", {"strategy": "weight", "weight_a": 0.5, "weight_b": 0.5})
    
    def test_feature_routing_distribution(self):
        """测试特征路由分布"""
        make_request("POST", "/ab/config", {
            "strategy": "feature",
            "weight_a": 0.5,
            "weight_b": 0.5
        })
        
        # 使用不同 user_id 测试
        total = 100
        model_a_count = 0
        
        for i in range(total):
            test_input = {
                "image": generate_random_mnist_image(),
                "user_id": f"user_{i}"
            }
            _, data = make_request("POST", "/predict", test_input)
            if data.get("model_used") == "model_a":
                model_a_count += 1
        
        # 验证大致 50/50 分布
        actual_a_ratio = model_a_count / total
        self.assertAlmostEqual(actual_a_ratio, 0.5, delta=0.15)
        
        print(f"✓ 特征路由分布测试通过: A={model_a_count}/{total} ({actual_a_ratio:.2%})")
        
        # 恢复
        make_request("POST", "/ab/config", {"strategy": "weight", "weight_a": 0.5, "weight_b": 0.5})


class TestMetrics(unittest.TestCase):
    """指标测试"""
    
    def test_get_metrics(self):
        """测试获取指标"""
        status, data = make_request("GET", "/ab/metrics")
        
        self.assertEqual(status, 200)
        self.assertIn("total_requests", data)
        self.assertIn("model_a_requests", data)
        self.assertIn("model_b_requests", data)
        self.assertIn("model_a_accuracy", data)
        self.assertIn("model_b_accuracy", data)
        self.assertIn("avg_latency_ms", data)
        self.assertIn("current_config", data)
        
        print(f"✓ 获取指标成功: 总请求={data['total_requests']}")
    
    def test_prometheus_metrics(self):
        """测试 Prometheus 指标端点"""
        response = requests.get(f"{BASE_URL}/metrics", timeout=TIMEOUT)
        
        self.assertEqual(response.status_code, 200)
        content = response.text
        
        # 验证关键指标存在
        self.assertIn("ab_test_requests_total", content)
        self.assertIn("ab_test_latency_seconds", content)
        self.assertIn("ab_test_current_weight_a", content)
        self.assertIn("ab_test_errors_total", content)
        
        print("✓ Prometheus 指标端点正常")


class TestConcurrency(unittest.TestCase):
    """并发测试"""
    
    def test_concurrent_requests(self):
        """测试并发请求处理"""
        num_requests = 20
        
        def make_prediction(i):
            test_input = generate_test_batch()
            test_input["user_id"] = f"concurrent_user_{i}"
            return make_request("POST", "/predict", test_input)
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_prediction, i) for i in range(num_requests)]
            results = [f.result() for f in as_completed(futures)]
        
        success_count = sum(1 for status, _ in results if status == 200)
        
        self.assertEqual(success_count, num_requests)
        print(f"✓ 并发测试通过: {success_count}/{num_requests} 请求成功")


class TestEndToEnd(unittest.TestCase):
    """端到端测试"""
    
    def test_full_ab_test_workflow(self):
        """测试完整 A/B 测试工作流"""
        print("\n=== 开始端到端测试 ===")
        
        # 1. 健康检查
        status, _ = make_request("GET", "/health")
        self.assertEqual(status, 200)
        print("1. ✓ 服务健康")
        
        # 2. 获取初始配置
        _, config = make_request("GET", "/ab/config")
        print(f"2. ✓ 初始配置: {config}")
        
        # 3. 发送一些请求
        for _ in range(10):
            make_request("POST", "/predict", generate_test_batch())
        print("3. ✓ 发送 10 个预测请求")
        
        # 4. 切换到全量 A
        make_request("POST", "/ab/config", {
            "strategy": "all_a",
            "weight_a": 1.0,
            "weight_b": 0.0
        })
        _, pred = make_request("POST", "/predict", generate_test_batch())
        self.assertEqual(pred["model_used"], "model_a")
        print("4. ✓ 切换到全量 A")
        
        # 5. 切换到权重策略
        make_request("POST", "/ab/config", {
            "strategy": "weight",
            "weight_a": 0.3,
            "weight_b": 0.7
        })
        print("5. ✓ 切换到 30/70 权重策略")
        
        # 6. 检查指标
        _, metrics = make_request("GET", "/ab/metrics")
        self.assertGreater(metrics["total_requests"], 10)
        print(f"6. ✓ 指标正常: 总请求={metrics['total_requests']}")
        
        # 7. 恢复默认配置
        make_request("POST", "/ab/config", {
            "strategy": "weight",
            "weight_a": 0.5,
            "weight_b": 0.5
        })
        print("7. ✓ 恢复默认配置")
        
        print("=== 端到端测试完成 ===\n")


# ============== 运行测试 ==============

def run_tests():
    """运行所有测试"""
    print("=" * 60)
    print("BentoML TensorFlow A/B 测试系统 - 测试套件")
    print("=" * 60)
    print(f"测试目标: {BASE_URL}")
    print()
    
    # 等待服务就绪
    print("等待服务就绪...")
    for i in range(30):
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                print("服务已就绪!\n")
                break
        except:
            pass
        time.sleep(1)
    else:
        print("服务未就绪，请确保服务已启动: bentoml serve ab_test_service.py:ABTestService")
        return
    
    # 运行测试
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加所有测试类
    suite.addTests(loader.loadTestsFromTestCase(TestHealthCheck))
    suite.addTests(loader.loadTestsFromTestCase(TestABConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestPrediction))
    suite.addTests(loader.loadTestsFromTestCase(TestABRouting))
    suite.addTests(loader.loadTestsFromTestCase(TestMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestConcurrency))
    suite.addTests(loader.loadTestsFromTestCase(TestEndToEnd))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    print(f"运行测试: {result.testsRun}")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n✅ 所有测试通过!")
    else:
        print("\n❌ 部分测试失败")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
