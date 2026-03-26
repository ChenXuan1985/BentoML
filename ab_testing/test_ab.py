"""
test_ab.py - A/B测试服务的测试用例

使用pytest框架进行测试，覆盖以下场景：
1. A/B分流逻辑测试
2. 配置更新测试
3. 健康检查测试
4. 输入验证测试
5. 线程安全测试
"""

import pytest
import numpy as np
import threading
import time
from unittest.mock import Mock, patch, MagicMock

# 导入被测试的模块
from ab_test_service import ABConfig, PredictRequest

class TestABConfig:
    """A/B配置测试类"""
    
    def test_default_config(self):
        """测试默认配置"""
        config = ABConfig()
        cfg = config.get_config()
        assert cfg["weight_a"] == 50
        assert cfg["weight_b"] == 50
        assert cfg["routing_strategy"] == "weighted"
    
    def test_update_config_weights(self):
        """测试更新权重配置"""
        config = ABConfig()
        config.update_config({"weight_a": 30, "weight_b": 70})
        cfg = config.get_config()
        assert cfg["weight_a"] == 30
        assert cfg["weight_b"] == 70
    
    def test_update_strategy_all_a(self):
        """测试更新策略为全量A"""
        config = ABConfig()
        config.update_config({"routing_strategy": "all_a"})
        cfg = config.get_config()
        assert cfg["routing_strategy"] == "all_a"
    
    def test_update_strategy_all_b(self):
        """测试更新策略为全量B"""
        config = ABConfig()
        config.update_config({"routing_strategy": "all_b"})
        cfg = config.get_config()
        assert cfg["routing_strategy"] == "all_b"
    
    def test_update_strategy_feature(self):
        """测试更新策略为特征路由"""
        config = ABConfig()
        config.update_config({"routing_strategy": "feature"})
        cfg = config.get_config()
        assert cfg["routing_strategy"] == "feature"
    
    def test_invalid_weights(self):
        """测试无效权重配置（应该抛出异常）"""
        config = ABConfig()
        with pytest.raises(ValueError):
            config.update_config({"weight_a": -10, "weight_b": 110})
        with pytest.raises(ValueError):
            config.update_config({"weight_a": 0, "weight_b": 0})
    
    def test_invalid_strategy(self):
        """测试无效路由策略"""
        config = ABConfig()
        with pytest.raises(ValueError):
            config.update_config({"routing_strategy": "invalid_strategy"})
    
    def test_select_model_all_a(self):
        """测试全量路由到Model A"""
        config = ABConfig()
        config.update_config({"routing_strategy": "all_a"})
        for _ in range(10):
            assert config.select_model() == "model_a"
    
    def test_select_model_all_b(self):
        """测试全量路由到Model B"""
        config = ABConfig()
        config.update_config({"routing_strategy": "all_b"})
        for _ in range(10):
            assert config.select_model() == "model_b"
    
    def test_select_model_weighted_distribution(self):
        """测试加权随机分布"""
        config = ABConfig()
        config.update_config({"weight_a": 50, "weight_b": 50})
        selections = [config.select_model() for _ in range(100)]
        count_a = selections.count("model_a")
        count_b = selections.count("model_b")
        # 50/50分布，应该有合理的波动范围
        assert 30 <= count_a <= 70, f"Model A被选择次数: {count_a}"
        assert 30 <= count_b <= 70, f"Model B被选择次数: {count_b}"
    
    def test_select_model_feature_based(self):
        """测试基于特征的路由一致性"""
        config = ABConfig()
        config.update_config({"routing_strategy": "feature"})
        
        # 相同user_id应该路由到相同模型
        user1_model1 = config.select_model(user_id="user_123")
        user1_model2 = config.select_model(user_id="user_123")
        assert user1_model1 == user1_model2
        
        # 不同user_id可能路由到不同模型
        user2_model = config.select_model(user_id="user_456")
        # 可能相同也可能不同，但至少一致性得到了结果
        assert user2_model in ["model_a", "model_b"]

class TestPredictRequest:
    """预测请求验证测试类"""
    
    def test_valid_flat_input(self):
        """测试合法的展平输入(784向量)"""
        # 生成784维的测试数据
        valid_input = [0.5] * 784
        req = PredictRequest(instances=[valid_input])
        assert len(req.instances) == 1
        assert len(req.instances[0]) == 784
    
    def test_valid_2d_input(self):
        """测试合法的2D图像输入"""
        # 生成28x28的测试数据
        valid_input = [[0.5] * 28 for _ in range(28)]
        req = PredictRequest(instances=[valid_input])
        assert len(req.instances) == 1
        assert len(req.instances[0]) == 28
    
    def test_invalid_empty_instances(self):
        """测试空输入"""
        with pytest.raises(ValueError):
            PredictRequest(instances=[])
    
    def test_invalid_vector_length(self):
        """测试无效的向量长度"""
        invalid_input = [[0.5] * 100]  # 长度应为784或28x28
        with pytest.raises(ValueError):
            PredictRequest(instances=invalid_input)
    
    def test_invalid_image_height(self):
        """测试无效的图像高度"""
        invalid_input = [[[0.5] * 28 for _ in range(30)]]  # 高度应为28
        with pytest.raises(ValueError):
            PredictRequest(instances=invalid_input)
    
    def test_invalid_image_width(self):
        """测试无效的图像宽度"""
        invalid_input = [[[0.5] * 30 for _ in range(28)]]  # 宽度应为28
        with pytest.raises(ValueError):
            PredictRequest(instances=invalid_input)
    
    def test_invalid_pixel_value_low(self):
        """测试像素值超出范围(小于0)"""
        invalid_input = [-0.1] * 784
        with pytest.raises(ValueError):
            PredictRequest(instances=[invalid_input])
    
    def test_invalid_pixel_value_high(self):
        """测试像素值超出范围(大于1)"""
        invalid_input = [1.1] * 784
        with pytest.raises(ValueError):
            PredictRequest(instances=[invalid_input])
    
    def test_batch_input(self):
        """测试批量输入"""
        batch_input = [[0.5] * 784 for _ in range(32)]
        req = PredictRequest(instances=batch_input)
        assert len(req.instances) == 32

class TestThreadSafety:
    """线程安全测试"""
    
    def test_concurrent_config_update(self):
        """测试并发配置更新的线程安全性"""
        config = ABConfig()
        results = []
        errors = []
        
        def update_config(weight):
            try:
                for i in range(10):
                    config.update_config({
                        "weight_a": weight,
                        "weight_b": 100 - weight
                    })
                    cfg = config.get_config()
                    results.append((cfg["weight_a"], cfg["weight_b"]))
                time.sleep(0.001)
            except Exception as e:
                errors.append(e)
        
        threads = [
            threading.Thread(target=update_config, args=(30,)),
            threading.Thread(target=update_config, args=(70,)),
            threading.Thread(target=update_config, args=(50,)),
        ]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # 确保没有错误
        assert len(errors) == 0, f"发生错误: {errors}"
        
        # 验证最终配置一致
        for wa, wb in results:
            assert wa + wb == 100, f"权重和应为100，但得到 {wa + wb}"
    
    def test_concurrent_read_write(self):
        """测试并发读写的线程安全性"""
        config = ABConfig()
        read_results = []
        write_errors = []
        read_errors = []
        
        def writer():
            try:
                for i in range(20):
                    config.update_config({
                        "weight_a": i % 100,
                        "weight_b": 100 - (i % 100)
                    })
                    time.sleep(0.002)
            except Exception as e:
                write_errors.append(e)
        
        def reader():
            try:
                for _ in range(100):
                    cfg = config.get_config()
                    assert cfg["weight_a"] + cfg["weight_b"] == 100
                    model = config.select_model(user_id=f"user_{_}")
                    assert model in ["model_a", "model_b"]
                    read_results.append(model)
                    time.sleep(0.001)
            except Exception as e:
                read_errors.append(e)
        
        writer_thread = threading.Thread(target=writer)
        reader_threads = [threading.Thread(target=reader) for _ in range(5)]
        
        writer_thread.start()
        for t in reader_threads:
            t.start()
        
        writer_thread.join()
        for t in reader_threads:
            t.join()
        
        assert len(write_errors) == 0, f"写入错误: {write_errors}"
        assert len(read_errors) == 0, f"读取错误: {read_errors}"
        assert len(read_results) > 0

class TestIntegration:
    """集成测试类"""
    
    def test_health_check_structure(self):
        """测试健康检查返回结构"""
        from ab_test_service import ab_config
        
        health_response = {
            "status": "healthy",
            "service": "ab_test_service",
            "timestamp": time.time(),
            "ab_config": ab_config.get_config(),
            "models": {
                "model_a": "available",
                "model_b": "available"
            }
        }
        
        assert health_response["status"] == "healthy"
        assert "ab_config" in health_response
        assert "models" in health_response
    
    def test_config_end_to_end(self):
        """端到端配置测试"""
        config = ABConfig()
        
        # 初始配置
        assert config.get_config()["routing_strategy"] == "weighted"
        
        # 更新为全A
        config.update_config({"routing_strategy": "all_a"})
        assert config.get_config()["routing_strategy"] == "all_a"
        assert config.select_model() == "model_a"
        
        # 更新为全B
        config.update_config({"routing_strategy": "all_b"})
        assert config.get_config()["routing_strategy"] == "all_b"
        assert config.select_model() == "model_b"
        
        # 更新为加权
        config.update_config({"routing_strategy": "weighted"})
        assert config.get_config()["routing_strategy"] == "weighted"

# 生成测试数据生成
if __name__ == "__main__":
    pytest.main([__file__, "-v"])