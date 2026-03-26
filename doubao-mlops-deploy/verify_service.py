"""
服务验证脚本 - 无需启动完整服务器
用于快速验证服务逻辑和功能
"""
import sys
sys.path.insert(0, '../src')

import json
import numpy as np
from service import IrisClassifier

def test_model_loading():
    """测试模型加载"""
    print("="*60)
    print("测试1: 模型加载")
    print("="*60)
    
    classifier = IrisClassifier()
    classifier.load_model()
    
    assert classifier.model is not None, "模型加载失败"
    assert classifier.bento_model is not None, "BentoModel加载失败"
    
    print(f"✓ 模型标签: {classifier.bento_model.tag}")
    print(f"✓ 元数据: {json.dumps(classifier.metadata, ensure_ascii=False, indent=2)}")
    print("✓ 模型加载测试通过")
    print()
    return classifier

def test_single_prediction(classifier):
    """测试单个预测"""
    print("="*60)
    print("测试2: 单个样本预测")
    print("="*60)
    
    # Setosa样本
    setosa_sample = np.array([[5.1, 3.5, 1.4, 0.2]], dtype=np.float32)
    
    # Versicolor样本
    versicolor_sample = np.array([[7.0, 3.2, 4.7, 1.4]], dtype=np.float32)
    
    # Virginica样本
    virginica_sample = np.array([[6.3, 3.3, 6.0, 2.5]], dtype=np.float32)
    
    for name, sample in [("Setosa", setosa_sample), ("Versicolor", versicolor_sample), ("Virginica", virginica_sample)]:
        result = classifier.model.predict(sample)
        proba = classifier.model.predict_proba(sample)
        pred_name = classifier.target_names[int(result[0])]
        print(f"  {name}: 预测={pred_name} (类别={result[0]}), 置信度={proba[0][int(result[0])]:.4f}")
        assert pred_name.lower() == name.lower(), f"预测错误: 期望{name}, 实际{pred_name}"
    
    print("✓ 单个样本预测测试通过")
    print()

def test_batch_prediction(classifier):
    """测试批量预测"""
    print("="*60)
    print("测试3: 批量预测")
    print("="*60)
    
    batch_data = np.array([
        [5.1, 3.5, 1.4, 0.2],   # Setosa
        [7.0, 3.2, 4.7, 1.4],   # Versicolor
        [6.3, 3.3, 6.0, 2.5],   # Virginica
        [5.0, 3.0, 1.5, 0.2],   # Setosa
        [6.0, 3.0, 4.5, 1.5],   # Versicolor
    ], dtype=np.float32)
    
    predictions = classifier.model.predict(batch_data)
    probabilities = classifier.model.predict_proba(batch_data)
    
    print(f"  批量大小: {len(batch_data)}")
    print(f"  预测结果: {predictions}")
    print(f"  预测名称: {[classifier.target_names[int(p)] for p in predictions]}")
    
    assert len(predictions) == 5, f"批量预测结果数量错误: 期望5, 实际{len(predictions)}"
    
    print("✓ 批量预测测试通过")
    print()

def test_input_validation(classifier):
    """测试输入验证"""
    print("="*60)
    print("测试4: 输入验证")
    print("="*60)
    
    # 有效输入
    valid_input = np.array([[5.1, 3.5, 1.4, 0.2]], dtype=np.float32)
    is_valid, msg = classifier._validate_input(valid_input)
    assert is_valid, f"有效输入验证失败: {msg}"
    print(f"  有效输入: ✓ {msg}")
    
    # 无效形状 (3个特征)
    invalid_shape = np.array([[5.1, 3.5, 1.4]], dtype=np.float32)
    is_valid, msg = classifier._validate_input(invalid_shape)
    assert not is_valid, "无效形状输入应该被拒绝"
    print(f"  无效形状: ✓ {msg}")
    
    # 超出范围值
    invalid_range = np.array([[100.0, 3.5, 1.4, 0.2]], dtype=np.float32)
    is_valid, msg = classifier._validate_input(invalid_range)
    assert not is_valid, "超出范围输入应该被拒绝"
    print(f"  超出范围: ✓ {msg}")
    
    # 负值
    negative_value = np.array([[-5.1, 3.5, 1.4, 0.2]], dtype=np.float32)
    is_valid, msg = classifier._validate_input(negative_value)
    assert not is_valid, "负值输入应该被拒绝"
    print(f"  负值输入: ✓ {msg}")
    
    # NaN值
    nan_input = np.array([[np.nan, 3.5, 1.4, 0.2]], dtype=np.float32)
    is_valid, msg = classifier._validate_input(nan_input)
    assert not is_valid, "NaN输入应该被拒绝"
    print(f"  NaN输入: ✓ {msg}")
    
    print("✓ 输入验证测试通过")
    print()

def test_health_check(classifier):
    """测试健康检查"""
    print("="*60)
    print("测试5: 健康检查")
    print("="*60)
    
    # 模拟context对象
    class MockContext:
        pass
    
    ctx = MockContext()
    result = classifier.health_check(ctx)
    
    print(f"  状态: {result.status}")
    print(f"  模型已加载: {result.model_loaded}")
    print(f"  内存使用: {result.memory_usage_mb:.2f} MB")
    print(f"  运行时间: {result.uptime_seconds:.2f} 秒")
    
    assert result.model_loaded, "健康检查显示模型未加载"
    assert result.status == "healthy", f"服务状态异常: {result.status}"
    
    print("✓ 健康检查测试通过")
    print()

def test_prediction_monitoring(classifier):
    """测试预测分布监控"""
    print("="*60)
    print("测试6: 预测分布监控")
    print("="*60)
    
    # 生成一些预测来填充监控窗口
    test_data = [
        [5.1, 3.5, 1.4, 0.2],   # Setosa
        [7.0, 3.2, 4.7, 1.4],   # Versicolor
        [6.3, 3.3, 6.0, 2.5],   # Virginica
    ] * 10  # 每个类别10次
    
    for features in test_data:
        input_data = np.array([features], dtype=np.float32)
        pred = classifier.model.predict(input_data)[0]
        classifier.prediction_monitor.add_prediction(int(pred))
    
    print(f"  监控窗口中的预测数: {len(classifier.prediction_monitor.predictions)}")
    print(f"  预测分布: {classifier.prediction_monitor.predictions[:5]}...")
    
    print("✓ 预测分布监控测试通过")
    print()

def main():
    """运行所有验证测试"""
    print("开始服务验证测试...")
    print()
    
    try:
        # 测试1: 模型加载
        classifier = test_model_loading()
        
        # 测试2: 单个预测
        test_single_prediction(classifier)
        
        # 测试3: 批量预测
        test_batch_prediction(classifier)
        
        # 测试4: 输入验证
        test_input_validation(classifier)
        
        # 测试5: 健康检查
        test_health_check(classifier)
        
        # 测试6: 预测监控
        test_prediction_monitoring(classifier)
        
        print("="*60)
        print("所有测试通过! ✓")
        print("="*60)
        
    except Exception as e:
        print(f"测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
