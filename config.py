# coding=utf-8
"""
碳交易价格预测系统配置文件
"""

# 模型通用配置
MODEL_CONFIG = {
    'batch_size': 64,
    'train_epochs': 50,
    'learning_rate': 0.0001,
    'seq_len': 30,
    'pred_len': 7,
    'dropout': 0.1,
    'n_block': 2,
    'patch': 8,
    'mix_layer_num': 3,
    'mix_layer_scale': 2,
    'alpha': 0.5,
    'norm': True,
    'layernorm': True,
    'seed': 2024,
}

# 各模型特定配置
MODEL_CONFIG['lstm'] = {
    'hidden_size': 128,
    'num_layers': 2,
    'bidirectional': False,
}

MODEL_CONFIG['gru'] = {
    'hidden_size': 128,
    'num_layers': 2,
    'bidirectional': False,
}

MODEL_CONFIG['transformer'] = {
    'd_model': 128,
    'nhead': 4,
    'num_layers': 3,
    'dim_feedforward': 256,
    'dropout': 0.1,
}

MODEL_CONFIG['amd'] = {
    'n_block': 2,
    'patch': 8,
    'mix_layer_num': 3,
    'mix_layer_scale': 2,
    'alpha': 0.5,
}

# 数据配置
DATA_CONFIG = {
    'data_dir': 'data',
    'checkpoint_dir': 'checkpoints',
    'model_dir': 'model',
    'evaluation_dir': 'evaluation',
    'visualization_dir': 'visualization',
}

# 支持的城市
CITIES = ['shanghai', 'guangdong', 'chongqing', 'hubei']

# 支持的模型类型
MODEL_TYPES = ['lstm', 'gru', 'transformer', 'amd']

# 评估指标
EVALUATION_METRICS = ['MAE', 'RMSE', 'MAPE', 'R2']
