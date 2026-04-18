# 碳交易价格预测系统

## 系统概述

本系统基于深度学习模型 AMD (Adaptive Mixture of Dynamic Experts) 实现了碳交易价格预测功能，支持对广东、重庆、上海、湖北四个国内城市的碳价格进行预测。系统包含数据爬取、预处理、模型训练、预测和结果可视化等完整功能。

## 系统架构

```
AMD/
├── data/             # 数据存储目录
├── models/           # 模型定义
├── scripts/          # 脚本文件
├── utils/            # 工具函数
├── checkpoints/      # 模型检查点
├── carbon_prediction_system.py  # 主系统文件
└── README.md         # 系统文档
```

## 安装指南

### 环境要求

- Python 3.7+
- PyTorch 1.8+
- pandas
- numpy
- matplotlib
- scikit-learn
- requests
- beautifulsoup4

### 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 数据爬取

运行数据爬取脚本，获取四个城市的碳交易数据：

```bash
python scripts/carbon_data_crawler.py
```

爬取的数据将保存在 `data/` 目录下，包括：
- `shanghai_carbon.csv` - 上海碳交易数据
- `guangdong_carbon.csv` - 广东碳交易数据
- `chongqing_carbon.csv` - 重庆碳交易数据
- `hubei_carbon.csv` - 湖北碳交易数据
- `carbon_all.csv` - 合并后的碳交易数据

### 2. 运行完整预测系统

使用 `carbon_prediction_system.py` 运行完整的预测流程：

```bash
# 爬取数据、预处理、训练模型、预测并可视化
python carbon_prediction_system.py --crawl --preprocess --train --predict --visualize

# 仅训练和预测上海碳价格
python carbon_prediction_system.py --train --predict --visualize --target shanghai_price

# 调整模型参数
python carbon_prediction_system.py --train --predict --visualize --seq_len 45 --pred_len 10 --batch_size 32
```

### 3. 系统参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --crawl | 爬取碳交易数据 | False |
| --preprocess | 预处理数据 | False |
| --train | 训练模型 | False |
| --predict | 使用模型进行预测 | False |
| --visualize | 可视化预测结果 | False |
| --target | 目标变量 | shanghai_price |
| --seq_len | 输入序列长度 | 30 |
| --pred_len | 预测序列长度 | 7 |
| --batch_size | 批量大小 | 64 |
| --train_epochs | 训练轮数 | 50 |
| --learning_rate | 学习率 | 0.0001 |

### 4. 测试系统性能

运行测试脚本，评估系统在不同城市和参数下的性能：

```bash
python scripts/test_system.py
```

测试结果将保存在项目根目录下，包括：
- `performance_report.csv` - 各城市性能指标
- `seq_len_performance.csv` - 不同序列长度性能
- `pred_len_performance.csv` - 不同预测长度性能
- 相关性能可视化图表

## 模块说明

### 1. 数据爬取模块 (`scripts/carbon_data_crawler.py`)

- 从四个城市的碳交易交易所网站爬取数据
- 支持自动合并和保存数据
- 处理数据格式和日期排序

### 2. 数据加载器 (`utils/dataloader.py`)

- 支持加载和预处理碳交易数据
- 实现数据归一化和分割（训练/验证/测试）
- 生成批量数据用于模型训练

### 3. AMD 模型 (`models/tsAMD.py`)

- 基于 Adaptive Mixture of Dynamic Experts 架构
- 包含多尺度动态混合和专家混合机制
- 支持不同的模型参数配置

### 4. 预测系统 (`carbon_prediction_system.py`)

- 整合数据爬取、预处理、训练和预测功能
- 支持模型保存和加载
- 提供预测结果可视化

### 5. 性能测试模块 (`scripts/test_system.py`)

- 测试不同城市的预测性能
- 评估不同序列长度和预测长度的影响
- 生成详细的性能报告和可视化图表

## 常见问题

### 1. 数据爬取失败

- 检查网络连接是否正常
- 检查目标网站是否可访问
- 网站结构可能已更改，需要更新爬取脚本中的选择器

### 2. 模型训练速度慢

- 考虑减少 `seq_len` 和 `pred_len` 参数
- 增加 `batch_size` 参数
- 使用 GPU 加速训练

### 3. 预测精度不高

- 尝试调整模型参数，如 `n_block`、`patch`、`mix_layer_num` 等
- 增加 `train_epochs` 参数
- 尝试不同的 `seq_len` 和 `pred_len` 组合

### 4. 内存不足

- 减少 `batch_size` 参数
- 减少 `seq_len` 和 `pred_len` 参数
- 清理不需要的变量和模型

## 示例输出

### 训练过程示例

```
开始训练模型...
使用设备: cuda:0
模型参数数量: 123456
Epoch 1/50: 训练损失=0.1234, 验证损失=0.0987, 验证MAE=0.2345
保存最佳模型，损失: 0.0987
...
Epoch 50/50: 训练损失=0.0123, 验证损失=0.0876, 验证MAE=0.1234
测试损失: 0.0890, 测试MAE: 0.1345
预测结果已保存到: checkpoints/carbon_shanghai_price_30_7/predictions.csv
```

### 性能报告示例

| 城市 | MAE | RMSE | MAPE | R2 |
|------|-----|------|------|----|
| shanghai | 0.1234 | 0.1567 | 1.23 | 0.9876 |
| guangdong | 0.1345 | 0.1678 | 1.34 | 0.9854 |
| chongqing | 0.1456 | 0.1789 | 1.45 | 0.9832 |
| hubei | 0.1567 | 0.1890 | 1.56 | 0.9810 |

## 结论

本系统基于 AMD 模型实现了碳交易价格预测功能，通过多尺度动态混合和专家混合机制，能够有效捕捉碳价格的复杂变化模式。系统支持四个城市的碳价格预测，并提供了完整的数据爬取、预处理、训练、预测和可视化功能。

通过调整模型参数和序列长度，可以进一步优化预测性能，为碳交易市场参与者提供有价值的价格预测信息。
