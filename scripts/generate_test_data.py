# coding=utf-8
"""
手动生成测试数据脚本
用于在训练完成后生成预测所需的测试数据
"""
import os
import sys
import numpy as np
from pathlib import Path

# 添加项目根目录到路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
PROJECT_ROOT = str(ROOT)
sys.path.insert(0, PROJECT_ROOT)

# 直接导入
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'utils'))
from dataloader import CustomDataLoader

def generate_test_data(city='guangdong'):
    """为指定城市生成测试数据"""
    
    print(f"开始为 {city} 生成测试数据...")
    
    # 配置参数
    config = {
        'data_file': os.path.join(ROOT, 'data', 'carbon_all_processed.csv'),
        'target': 'GDEA_收盘价' if city == 'guangdong' else 'HBEA_收盘价',
        'feature_type': 'MS',
        'seq_len': 32,
        'pred_len': 7,
        'batch_size': 32,
    }
    
    # 加载数据
    data_loader = CustomDataLoader(
        config['data_file'],
        config['batch_size'],
        config['seq_len'],
        config['pred_len'],
        config['feature_type'],
        config['target']
    )
    
    # 获取测试数据
    test_data = data_loader.get_test()
    
    # 收集所有测试数据
    X_test_list = []
    y_test_list = []
    for batch_x, batch_y in test_data:
        X_test_list.append(batch_x.numpy())
        y_test_list.append(batch_y.numpy())
    
    X_test = np.concatenate(X_test_list, axis=0)
    y_test = np.concatenate(y_test_list, axis=0)
    
    # 保存测试数据
    test_dir = os.path.join(ROOT, 'data', 'model_input', city)
    os.makedirs(test_dir, exist_ok=True)
    
    np.save(os.path.join(test_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(test_dir, 'y_test.npy'), y_test)
    
    print(f"✅ 测试数据已保存到：{test_dir}")
    print(f"📊 数据形状：X_test={X_test.shape}, y_test={y_test.shape}")
    
    return X_test, y_test

if __name__ == '__main__':
    # 为广东生成测试数据
    print("="*60)
    print("为广东生成测试数据")
    print("="*60)
    generate_test_data('guangdong')
    
    # 为湖北生成测试数据
    print("\n" + "="*60)
    print("为湖北生成测试数据")
    print("="*60)
    generate_test_data('hubei')
    
    print("\n✅ 所有测试数据生成完成！")
