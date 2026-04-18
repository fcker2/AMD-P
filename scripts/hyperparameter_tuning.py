import os
import sys
from pathlib import Path
import torch
import numpy as np
from sklearn.model_selection import ParameterGrid

# 添加项目根目录到路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # 项目根目录
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from utils.dataloader import CustomDataLoader
from models.tsAMD import AMD

def evaluate_model(params, data_path):
    """评估给定参数的模型性能"""
    # 设置设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 加载数据
    data_loader = CustomDataLoader(
        data_path,
        batch_size=params['batch_size'],
        seq_len=params['seq_len'],
        pred_len=params['pred_len'],
        feature_type=params['feature_type'],
        target=params['target'],
    )
    
    train_data = data_loader.get_train()
    val_data = data_loader.get_val()
    
    # 创建模型
    model = AMD(
        input_shape=(params['seq_len'], data_loader.n_feature),
        pred_len=params['pred_len'],
        dropout=params['dropout'],
        n_block=params['n_block'],
        patch=params['patch'],
        k=params['mix_layer_num'],
        c=params['mix_layer_scale'],
        alpha=params['alpha'],
        target_slice=data_loader.target_slice,
        norm=params['norm'],
        layernorm=params['layernorm']
    ).to(device)
    
    # 设置优化器和损失函数
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=1e-9)
    
    # 训练模型
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    for epoch in range(params['train_epochs']):
        # 训练
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_data:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs, moe_loss = model(batch_x)
            loss = criterion(outputs, batch_y) + moe_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_data:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs, moe_loss = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        val_loss /= len(val_data)
        
        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    return best_val_loss

def hyperparameter_tuning(data_path):
    """网格搜索调优超参数"""
    # 定义参数网格
    param_grid = {
        'batch_size': [32, 64, 128],
        'seq_len': [20, 30, 40],
        'pred_len': [5, 7, 10],
        'n_block': [1, 2, 3],
        'patch': [4, 8, 16],
        'mix_layer_num': [2, 3, 4],
        'mix_layer_scale': [2, 3],
        'alpha': [0.0, 0.5, 1.0],
        'dropout': [0.05, 0.1, 0.15],
        'learning_rate': [0.00005, 0.0001, 0.0002],
        'train_epochs': [30],
        'feature_type': ['M'],
        'target': ['shanghai_price'],
        'norm': [True],
        'layernorm': [True]
    }
    
    # 生成参数组合
    grid = ParameterGrid(param_grid)
    
    # 记录最佳参数和性能
    best_params = None
    best_loss = float('inf')
    
    # 遍历参数组合
    for i, params in enumerate(grid):
        print(f"正在评估第 {i+1}/{len(grid)} 组参数...")
        print(params)
        
        try:
            loss = evaluate_model(params, data_path)
            print(f"验证损失: {loss}")
            
            if loss < best_loss:
                best_loss = loss
                best_params = params
                print(f"找到更好的参数组合! 损失: {best_loss}")
        except Exception as e:
            print(f"评估失败: {e}")
        
        print("-" * 50)
    
    # 保存最佳参数
    if best_params:
        import json
        best_params['best_loss'] = best_loss
        with open(os.path.join(ROOT, 'best_params.json'), 'w') as f:
            json.dump(best_params, f, indent=4)
        print("最佳参数已保存到 best_params.json")
        print(f"最佳参数: {best_params}")
        print(f"最佳损失: {best_loss}")
    
    return best_params, best_loss

if __name__ == '__main__':
    # 碳交易数据路径
    data_path = os.path.join(ROOT, 'data', 'carbon_all.csv')
    
    # 检查数据文件是否存在
    if not os.path.exists(data_path):
        print(f"数据文件不存在: {data_path}")
        print("请先运行碳交易数据爬取脚本")
        sys.exit(1)
    
    # 开始参数调优
    print("开始超参数调优...")
    best_params, best_loss = hyperparameter_tuning(data_path)
