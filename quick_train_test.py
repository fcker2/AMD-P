"""
快速训练测试脚本 - 验证模型训练功能
"""
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from carbon_prediction_system import CarbonPredictionSystem

# 测试配置
config = {
    'data_file': os.path.join(ROOT, 'data', 'carbon_all_processed.csv'),
    'target': 'GDEA_收盘价',
    'feature_type': 'MS',
    'seq_len': 32,
    'pred_len': 7,
    'batch_size': 32,
    'train_epochs': 5,  # 只训练 5 个 epoch 用于测试
    'learning_rate': 0.00001,
    'seed': 2024,
    'n_block': 1,
    'patch': 8,
    'mix_layer_num': 2,
    'mix_layer_scale': 2,
    'alpha': 0.1,
    'dropout': 0.3,
    'norm': True,
    'layernorm': True
}

print("=" * 60)
print("开始快速训练测试...")
print("=" * 60)

try:
    system = CarbonPredictionSystem(config)
    model_path = system.train_model()
    
    if model_path and os.path.exists(model_path):
        print("\n" + "=" * 60)
        print("训练成功完成！")
        print(f"模型保存到：{model_path}")
        print(f"目录内容：{os.listdir(model_path)}")
        print("=" * 60)
    else:
        print("\n训练失败：模型路径不存在")
        
except Exception as e:
    print(f"\n训练失败：{e}")
    import traceback
    traceback.print_exc()
