# coding=utf-8
"""
简单测试脚本 - 验证系统基本功能
"""
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from carbon_prediction_system import CarbonPredictionSystem

def main():
    print("="*60)
    print("碳交易价格预测系统 - 基本功能测试")
    print("="*60)
    
    # 创建系统实例
    config = {
        'data_file': os.path.join(ROOT, 'data', 'carbon_all.csv'),
        'target': 'GDEA_收盘价',
        'feature_type': 'M',
        'seq_len': 32,
        'pred_len': 7,
        'batch_size': 32,
        'train_epochs': 3,  # 减少 epoch 数
        'learning_rate': 0.00001,  # 降低学习率
        'seed': 2024,
        'n_block': 2,
        'patch': 4,
        'mix_layer_num': 3,
        'mix_layer_scale': 2,
        'alpha': 0.5,
        'dropout': 0.1,
        'norm': True,
        'layernorm': True
    }
    
    print("\n配置参数：")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    system = CarbonPredictionSystem(config)
    
    # 测试数据预处理
    print("\n" + "="*60)
    print("步骤 1: 数据预处理")
    print("="*60)
    success = system.preprocess_data()
    if not success:
        print("数据预处理失败!")
        return
    
    # 测试模型训练
    print("\n" + "="*60)
    print("步骤 2: 模型训练（测试模式，仅 5 个 epoch）")
    print("="*60)
    model_path = system.train_model()
    if not model_path:
        print("模型训练失败!")
        return
    
    # 测试预测
    print("\n" + "="*60)
    print("步骤 3: 模型预测")
    print("="*60)
    predictions, actuals = system.predict(model_path)
    if predictions is None:
        print("预测失败!")
        return
    
    print(f"预测形状：{predictions.shape}")
    print(f"实际值形状：{actuals.shape}")
    
    # 测试可视化
    print("\n" + "="*60)
    print("步骤 4: 结果可视化")
    print("="*60)
    save_path = os.path.join(model_path, 'test_predictions.png')
    system.visualize_results(predictions, actuals, save_path)
    
    print("\n" + "="*60)
    print("测试完成！所有基本功能正常运行")
    print("="*60)

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n测试过程中出现错误：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
