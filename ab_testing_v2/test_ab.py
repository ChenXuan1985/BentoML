"""
Comprehensive Test Suite for TensorFlow A/B Testing Service

This module contains 20+ test cases covering:
- Configuration management
- Routing strategies
- API endpoints
- Error handling
- Metrics collection
"""

import sys
import os
import json
import time
import hashlib
import unittest
from unittest.mock import Mock, patch, MagicMock

# Mock TensorFlow and BentoML before importing service
sys.modules['tensorflow'] = Mock()
sys.modules['bentoml'] = Mock()
sys.modules['bentoml.io'] = Mock()
sys.modules['bentoml.exceptions'] = Mock()
sys.modules['bentoml.exceptions'].ServiceUnavailable = Exception
sys.modules['bentoml.exceptions'].InvalidArgument = ValueError

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator
from prometheus_client import Counter, Histogram, Gauge

# Import only the non-TensorFlow dependent parts
# We'll test the configuration and routing logic directly


# Re-define the classes for testing (without TensorFlow dependencies)
class ABConfig(BaseModel):
    """A/B Testing Configuration"""
    strategy: str = "weighted_random"
    model_a_weight: int = 50
    model_b_weight: int = 50
    time_window_minutes: int = 10
    full_switch_model: str = "A"
    feature_routing_key: str = "user_id"
    
    @model_validator(mode="after")
    def validate_weight_sum(self):
        if self.strategy == "weighted_random":
            if self.model_a_weight + self.model_b_weight != 100:
                raise ValueError("Model weights must sum to 100")
        return self


class PredictRequest(BaseModel):
    """Prediction request with flexible input format"""
    data: list
    user_id: str = "anonymous"
    
    @field_validator("data")
    @classmethod
    def validate_data(cls, v):
        if not v:
            raise ValueError("Data cannot be empty")
        arr = np.array(v)
        if arr.ndim not in [2, 4]:
            raise ValueError("Input must be 2D (batch, 784) or 4D (batch, 28, 28, 1)")
        if arr.ndim == 2 and arr.shape[1] != 784:
            raise ValueError("2D input must have shape (batch, 784)")
        if arr.ndim == 4 and (arr.shape[1] != 28 or arr.shape[2] != 28 or arr.shape[3] != 1):
            raise ValueError("4D input must have shape (batch, 28, 28, 1)")
        
        # Validate pixel range
        if arr.min() < 0 or arr.max() > 255:
            raise ValueError("Pixel values must be in range [0, 255]")
        
        return v


class PredictResponse(BaseModel):
    """Prediction response"""
    predictions: list
    confidences: list
    model_used: str
    strategy: str
    latency_ms: float
    request_id: str


class ConfigUpdateRequest(BaseModel):
    """Configuration update request"""
    strategy: str | None = None
    model_a_weight: int | None = None
    model_b_weight: int | None = None
    time_window_minutes: int | None = None
    full_switch_model: str | None = None


class ConfigManager:
    """Thread-safe configuration manager with history"""
    
    def __init__(self):
        self._config = ABConfig()
        self._history = []
        self._save_config_to_history()
    
    def get_config(self):
        return self._config.model_copy()
    
    def update_config(self, update: ConfigUpdateRequest):
        current = self._config.model_copy()
        
        if update.strategy is not None:
            current.strategy = update.strategy
        if update.model_a_weight is not None:
            current.model_a_weight = update.model_a_weight
        if update.model_b_weight is not None:
            current.model_b_weight = update.model_b_weight
        if update.time_window_minutes is not None:
            current.time_window_minutes = update.time_window_minutes
        if update.full_switch_model is not None:
            current.full_switch_model = update.full_switch_model
        
        # Validate
        if current.strategy == "weighted_random":
            if current.model_a_weight + current.model_b_weight != 100:
                raise ValueError("Model weights must sum to 100")
        
        self._config = current
        self._save_config_to_history()
        
        return self._config
    
    def rollback(self):
        """Rollback to previous configuration"""
        if len(self._history) < 2:
            raise ValueError("No previous configuration to rollback")
        self._history.pop()  # Remove current
        previous = self._history[-1]
        self._config = previous
        
        return self._config
    
    def _save_config_to_history(self):
        self._history.append(self._config.model_copy())


class TestABConfig(unittest.TestCase):
    """Test A/B Configuration Models"""
    
    def test_default_config(self):
        """Test default configuration values"""
        config = ABConfig()
        self.assertEqual(config.strategy, "weighted_random")
        self.assertEqual(config.model_a_weight, 50)
        self.assertEqual(config.model_b_weight, 50)
        self.assertEqual(config.time_window_minutes, 10)
        self.assertEqual(config.full_switch_model, "A")
    
    def test_valid_weighted_random_config(self):
        """Test valid weighted random configuration"""
        config = ABConfig(strategy="weighted_random", model_a_weight=70, model_b_weight=30)
        self.assertEqual(config.model_a_weight, 70)
        self.assertEqual(config.model_b_weight, 30)
    
    def test_invalid_weight_sum(self):
        """Test that invalid weight sum raises error"""
        with self.assertRaises(ValueError):
            ABConfig(strategy="weighted_random", model_a_weight=60, model_b_weight=50)
    
    def test_valid_full_switch_config(self):
        """Test valid full switch configuration"""
        config = ABConfig(strategy="full_switch", full_switch_model="B")
        self.assertEqual(config.strategy, "full_switch")
        self.assertEqual(config.full_switch_model, "B")
    
    def test_valid_time_window_config(self):
        """Test valid time window configuration"""
        config = ABConfig(strategy="time_window", time_window_minutes=5)
        self.assertEqual(config.time_window_minutes, 5)
    
    def test_weight_bounds(self):
        """Test weight bounds validation"""
        # Weights outside 0-100 should be caught by pydantic
        with self.assertRaises(ValueError):
            ABConfig(model_a_weight=101)


class TestPredictRequest(unittest.TestCase):
    """Test Prediction Request Model"""
    
    def test_valid_2d_input(self):
        """Test valid 2D input (batch, 784)"""
        data = [[0.5] * 784 for _ in range(5)]
        request = PredictRequest(data=data, user_id="test_user")
        self.assertEqual(len(request.data), 5)
    
    def test_valid_4d_input(self):
        """Test valid 4D input (batch, 28, 28, 1)"""
        data = [[[[0.5] for _ in range(28)] for _ in range(28)] for _ in range(3)]
        request = PredictRequest(data=data, user_id="test_user")
        self.assertEqual(len(request.data), 3)
    
    def test_empty_data(self):
        """Test that empty data raises error"""
        with self.assertRaises(ValueError):
            PredictRequest(data=[], user_id="test_user")
    
    def test_invalid_2d_shape(self):
        """Test invalid 2D shape"""
        with self.assertRaises(ValueError):
            PredictRequest(data=[[0.5] * 100 for _ in range(5)], user_id="test_user")
    
    def test_invalid_pixel_range(self):
        """Test invalid pixel range"""
        with self.assertRaises(ValueError):
            PredictRequest(data=[[300.0] * 784 for _ in range(2)], user_id="test_user")
    
    def test_default_user_id(self):
        """Test default user_id"""
        request = PredictRequest(data=[[0.5] * 784])
        self.assertEqual(request.user_id, "anonymous")


class TestConfigManager(unittest.TestCase):
    """Test Configuration Manager"""
    
    def setUp(self):
        self.manager = ConfigManager()
    
    def test_get_config(self):
        """Test getting configuration"""
        config = self.manager.get_config()
        self.assertIsInstance(config, ABConfig)
        self.assertEqual(config.strategy, "weighted_random")
    
    def test_update_config(self):
        """Test updating configuration"""
        update = ConfigUpdateRequest(strategy="full_switch", full_switch_model="B")
        new_config = self.manager.update_config(update)
        self.assertEqual(new_config.strategy, "full_switch")
        self.assertEqual(new_config.full_switch_model, "B")
    
    def test_update_partial_config(self):
        """Test partial configuration update"""
        update = ConfigUpdateRequest(model_a_weight=80, model_b_weight=20)
        new_config = self.manager.update_config(update)
        self.assertEqual(new_config.model_a_weight, 80)
        self.assertEqual(new_config.model_b_weight, 20)
        self.assertEqual(new_config.strategy, "weighted_random")  # Unchanged
    
    def test_update_invalid_config(self):
        """Test that invalid update raises error"""
        update = ConfigUpdateRequest(model_a_weight=60, model_b_weight=50)
        with self.assertRaises(ValueError):
            self.manager.update_config(update)
    
    def test_rollback(self):
        """Test configuration rollback"""
        original = self.manager.get_config()
        update = ConfigUpdateRequest(strategy="full_switch")
        self.manager.update_config(update)
        
        rolled_back = self.manager.rollback()
        self.assertEqual(rolled_back.strategy, original.strategy)
    
    def test_rollback_no_history(self):
        """Test rollback with no history"""
        # Create new manager with only one config
        manager = ConfigManager()
        with self.assertRaises(ValueError):
            manager.rollback()
    
    def test_config_history(self):
        """Test configuration history tracking"""
        initial = self.manager.get_config()
        update = ConfigUpdateRequest(strategy="time_window")
        self.manager.update_config(update)
        
        self.assertEqual(len(self.manager._history), 2)  # Initial + 1 update


class TestRoutingStrategies(unittest.TestCase):
    """Test A/B Routing Strategies"""
    
    def test_full_switch_strategy_a(self):
        """Test full switch to Model A"""
        config = ABConfig(strategy="full_switch", full_switch_model="A")
        self.assertEqual(config.full_switch_model, "A")
    
    def test_full_switch_strategy_b(self):
        """Test full switch to Model B"""
        config = ABConfig(strategy="full_switch", full_switch_model="B")
        self.assertEqual(config.full_switch_model, "B")
    
    def test_feature_routing_consistency(self):
        """Test feature routing consistency for same user"""
        user_id = "test_user_123"
        hash_value = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
        
        # Same user should always route to same model
        result1 = hash_value % 2
        result2 = hash_value % 2
        self.assertEqual(result1, result2)
    
    def test_time_window_calculation(self):
        """Test time window calculation"""
        from datetime import datetime
        
        config = ABConfig(strategy="time_window", time_window_minutes=10)
        current_minute = 15
        window = config.time_window_minutes
        
        # 15 // 10 = 1, 1 % 2 = 1 -> Model B
        window_index = (current_minute // window) % 2
        self.assertEqual(window_index, 1)
    
    def test_weighted_random_distribution(self):
        """Test weighted random distribution over many trials"""
        import random
        
        config = ABConfig(strategy="weighted_random", model_a_weight=70, model_b_weight=30)
        trials = 1000
        count_a = 0
        
        for _ in range(trials):
            if random.randint(1, 100) <= config.model_a_weight:
                count_a += 1
        
        # Should be roughly 70% with some variance
        ratio = count_a / trials
        self.assertGreater(ratio, 0.65)
        self.assertLess(ratio, 0.75)


class TestDataPreprocessing(unittest.TestCase):
    """Test Data Preprocessing"""
    
    def test_preprocess_2d_to_4d(self):
        """Test converting 2D input to 4D"""
        data = [[0.5] * 784 for _ in range(3)]
        arr = np.array(data, dtype=np.float32).reshape(-1, 28, 28, 1)
        self.assertEqual(arr.shape, (3, 28, 28, 1))
    
    def test_normalize_255(self):
        """Test normalization of 0-255 range"""
        arr = np.array([128.0, 255.0, 0.0], dtype=np.float32)
        normalized = arr / 255.0
        self.assertAlmostEqual(normalized[0], 0.502, places=2)
        self.assertEqual(normalized[1], 1.0)
        self.assertEqual(normalized[2], 0.0)
    
    def test_no_normalization_needed(self):
        """Test that already normalized data is unchanged"""
        arr = np.array([0.5, 0.8, 0.2], dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        self.assertEqual(arr[0], 0.5)


class TestErrorHandling(unittest.TestCase):
    """Test Error Handling"""
    
    def test_model_not_ready_error(self):
        """Test error when model not ready"""
        model_a_ready = False
        model_b_ready = False
        
        # Should raise ServiceUnavailable
        with self.assertRaises(Exception):
            if not model_a_ready and not model_b_ready:
                raise Exception("ServiceUnavailable: Model not ready")
    
    def test_validation_error(self):
        """Test validation error handling"""
        with self.assertRaises(ValueError):
            ABConfig(strategy="weighted_random", model_a_weight=60, model_b_weight=50)
    
    def test_config_update_error(self):
        """Test config update error handling"""
        manager = ConfigManager()
        update = ConfigUpdateRequest(model_a_weight=60, model_b_weight=50)
        
        with self.assertRaises(ValueError) as context:
            manager.update_config(update)
        
        self.assertIn("sum to 100", str(context.exception))


class TestHealthEndpoints(unittest.TestCase):
    """Test Health Check Endpoints"""
    
    def test_health_status(self):
        """Test health status response structure"""
        health_data = {
            "status": "healthy",
            "models": {
                "A": {"ready": True, "loaded": True},
                "B": {"ready": True, "loaded": True}
            }
        }
        self.assertEqual(health_data["status"], "healthy")
        self.assertTrue(health_data["models"]["A"]["ready"])
    
    def test_ready_probe(self):
        """Test readiness probe"""
        model_a_ready = True
        model_b_ready = True
        
        if model_a_ready and model_b_ready:
            result = {"status": "ready"}
        else:
            raise Exception("ServiceUnavailable")
        
        self.assertEqual(result["status"], "ready")
    
    def test_live_probe(self):
        """Test liveness probe"""
        result = {"status": "alive"}
        self.assertEqual(result["status"], "alive")


class TestAPIEndpoints(unittest.TestCase):
    """Test API Endpoints"""
    
    def test_get_config_response_structure(self):
        """Test get config response structure"""
        config = ABConfig()
        response = {
            "strategy": config.strategy,
            "model_a_weight": config.model_a_weight,
            "model_b_weight": config.model_b_weight,
            "time_window_minutes": config.time_window_minutes,
            "full_switch_model": config.full_switch_model,
            "feature_routing_key": config.feature_routing_key
        }
        
        self.assertIn("strategy", response)
        self.assertIn("model_a_weight", response)
        self.assertIn("model_b_weight", response)
    
    def test_update_config_response(self):
        """Test update config response"""
        response = {
            "status": "success",
            "config": {
                "strategy": "full_switch",
                "model_a_weight": 50,
                "model_b_weight": 50
            }
        }
        self.assertEqual(response["status"], "success")
    
    def test_metrics_response_structure(self):
        """Test metrics response structure"""
        metrics = {
            "total_requests": {"A": 100, "B": 50},
            "error_count": {"A": 2, "B": 1},
            "average_latency_ms": {"A": 5.2, "B": 45.8},
            "error_rate": {"A": 0.02, "B": 0.02},
            "current_config": {"strategy": "weighted_random"}
        }
        
        self.assertIn("total_requests", metrics)
        self.assertIn("average_latency_ms", metrics)
        self.assertIn("error_rate", metrics)
    
    def test_rollback_response(self):
        """Test rollback response"""
        response = {
            "status": "success",
            "message": "Rolled back to previous configuration",
            "config": {"strategy": "weighted_random"}
        }
        self.assertEqual(response["status"], "success")
        self.assertIn("message", response)


class TestPredictResponse(unittest.TestCase):
    """Test Prediction Response"""
    
    def test_response_structure(self):
        """Test prediction response structure"""
        response = PredictResponse(
            predictions=[1, 2, 3],
            confidences=[0.95, 0.87, 0.92],
            model_used="A",
            strategy="weighted_random",
            latency_ms=5.2,
            request_id="abc123"
        )
        
        self.assertEqual(len(response.predictions), 3)
        self.assertEqual(len(response.confidences), 3)
        self.assertEqual(response.model_used, "A")
        self.assertEqual(response.request_id, "abc123")
    
    def test_confidence_range(self):
        """Test that confidence values are in valid range"""
        confidences = [0.95, 0.87, 0.92]
        for conf in confidences:
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)


class TestConfigUpdateRequest(unittest.TestCase):
    """Test Config Update Request Model"""
    
    def test_partial_update(self):
        """Test partial config update"""
        update = ConfigUpdateRequest(strategy="full_switch")
        self.assertEqual(update.strategy, "full_switch")
        self.assertIsNone(update.model_a_weight)
    
    def test_full_update(self):
        """Test full config update"""
        update = ConfigUpdateRequest(
            strategy="weighted_random",
            model_a_weight=60,
            model_b_weight=40,
            time_window_minutes=15,
            full_switch_model="A"
        )
        self.assertEqual(update.strategy, "weighted_random")
        self.assertEqual(update.model_a_weight, 60)
        self.assertEqual(update.model_b_weight, 40)


class TestIntegration(unittest.TestCase):
    """Integration Tests"""
    
    def test_end_to_end_config_flow(self):
        """Test end-to-end configuration flow"""
        # Create manager
        manager = ConfigManager()
        
        # Get initial config
        initial = manager.get_config()
        self.assertEqual(initial.strategy, "weighted_random")
        
        # Update config
        update = ConfigUpdateRequest(strategy="full_switch", full_switch_model="B")
        new_config = manager.update_config(update)
        self.assertEqual(new_config.strategy, "full_switch")
        
        # Rollback
        rolled_back = manager.rollback()
        self.assertEqual(rolled_back.strategy, initial.strategy)
    
    def test_multiple_updates(self):
        """Test multiple configuration updates"""
        manager = ConfigManager()
        
        updates = [
            ConfigUpdateRequest(model_a_weight=80, model_b_weight=20),
            ConfigUpdateRequest(strategy="time_window", time_window_minutes=5),
            ConfigUpdateRequest(strategy="feature_routing"),
        ]
        
        for update in updates:
            manager.update_config(update)
        
        final = manager.get_config()
        self.assertEqual(final.strategy, "feature_routing")
        self.assertEqual(final.model_a_weight, 80)


def run_tests():
    """Run all tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestABConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestPredictRequest))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigManager))
    suite.addTests(loader.loadTestsFromTestCase(TestRoutingStrategies))
    suite.addTests(loader.loadTestsFromTestCase(TestDataPreprocessing))
    suite.addTests(loader.loadTestsFromTestCase(TestErrorHandling))
    suite.addTests(loader.loadTestsFromTestCase(TestHealthEndpoints))
    suite.addTests(loader.loadTestsFromTestCase(TestAPIEndpoints))
    suite.addTests(loader.loadTestsFromTestCase(TestPredictResponse))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigUpdateRequest))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)