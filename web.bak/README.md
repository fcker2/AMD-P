# 碳交易价格预测系统 - Web 应用

## 项目简介

本系统是基于 AMD 模型开发的碳交易价格预测系统的 Web 应用界面。

## 文件夹结构

```
web.bak/
├── app.py                  # Flask 应用主入口
├── templates/              # HTML 模板文件夹
│   ├── base.html          # 基础模板
│   ├── login.html         # 登录页面
│   ├── dashboard.html     # 控制面板页面
│   ├── data_collection.html # 数据采集与预处理页面
│   ├── model_training.html  # 模型训练页面
│   ├── prediction_results.html # 预测结果查询页面
│   └── history.html       # 历史记录页面
├── static/                 # 静态文件文件夹
│   ├── css/               # CSS 样式文件夹
│   │   └── style.css      # 自定义样式
│   └── js/                # JavaScript 文件夹
├── start_web.bat          # Windows 批处理启动脚本
├── start_web.ps1          # PowerShell 启动脚本
└── README.md              # 本文件
```

## 配置说明

### 1. 项目根目录配置

在 `app.py` 文件中，已经配置了项目根目录：

```python
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # web.bak 目录
PROJECT_ROOT = ROOT.parents[0]  # AMD 项目根目录
```

### 2. 依赖模块

系统依赖以下模块：

- `flask`: Web 框架
- `torch`: PyTorch 深度学习框架
- `numpy`: 数值计算
- `pandas`: 数据处理
- `scikit-learn`: 机器学习工具

所有依赖模块都在 AMD 项目根目录的 `requirements.txt` 文件中定义。

### 3. 路径配置

系统使用以下路径配置：

| 路径变量 | 说明 | 默认路径 |
|---------|------|---------|
| `PROJECT_ROOT` | 项目根目录 | `D:\AA\学习\毕设\李嘉奕\代码\AMD` |
| `data_dir` | 数据文件夹 | `{PROJECT_ROOT}\data` |
| `checkpoint_dir` | 检查点文件夹 | `{PROJECT_ROOT}\checkpoints` |
| `model_dir` | 模型文件夹 | `{PROJECT_ROOT}\model` |
| `evaluation_dir` | 评估结果文件夹 | `{PROJECT_ROOT}\evaluation` |

## 启动方式

### 方式一：使用启动脚本（推荐）

1. **Windows 批处理脚本**
   ```bash
   cd D:\AA\学习\毕设\李嘉奕\代码\AMD
   web.bak\start_web.bat
   ```

2. **PowerShell 脚本**
   ```powershell
   cd D:\AA\学习\毕设\李嘉奕\代码\AMD
   .\web.bak\start_web.ps1
   ```

### 方式二：直接运行

```bash
cd D:\AA\学习\毕设\李嘉奕\代码\AMD
python -m web.bak.app
```

### 方式三：使用 Flask 命令

```bash
cd D:\AA\学习\毕设\李嘉奕\代码\AMD
set FLASK_APP=web.bak.app
flask run --host=0.0.0.0 --port=5000
```

## 访问信息

- **访问地址**: http://localhost:5000
- **初始账号**: admin / admin123
- **调试模式**: 已启用（修改代码后自动重载）

## 功能模块

### 1. 数据采集与预处理
- 数据编码检测与转换
- 缺失值处理
- 数据归一化
- 短期/长期预测数据准备

### 2. 模型训练
- 支持多种模型：LSTM、GRU、Transformer、AMD
- 多城市支持：上海、广东、湖北、重庆
- 训练进度实时显示
- 训练日志查看
- 短期/长期任务类型选择

### 3. 预测结果查询
- 预测结果可视化
- 评估指标对比（MAE、RMSE、MAPE、R²）
- 按城市、模型类型、预测步长筛选
- 预测结果导出

### 4. 历史记录
- 训练历史记录查看
- 步长信息显示
- 评估指标历史对比

## API 接口

### 训练相关

| 接口 | 方法 | 说明 |
|-----|------|------|
| `/api/start_training` | POST | 开始训练模型 |
| `/api/training_status` | GET | 获取训练状态 |
| `/api/stop_training` | POST | 停止训练 |

### 预测相关

| 接口 | 方法 | 说明 |
|-----|------|------|
| `/api/get_prediction_data` | POST | 获取预测图表数据 |
| `/api/get_prediction_results` | GET | 获取预测结果列表 |

### 评估相关

| 接口 | 方法 | 说明 |
|-----|------|------|
| `/api/get_evaluation_results` | GET | 获取评估指标对比 |

### 历史相关

| 接口 | 方法 | 说明 |
|-----|------|------|
| `/api/get_history` | GET | 获取历史记录 |

## 数据文件要求

### 1. 原始数据文件
- 位置: `{PROJECT_ROOT}\data\carbon_all.csv`
- 格式: CSV 文件
- 编码: UTF-8

### 2. 预处理后数据文件
- 短期数据: `{PROJECT_ROOT}\data\carbon_all_processed_short.csv`
- 长期数据: `{PROJECT_ROOT}\data\carbon_all_processed_long.csv`

### 3. 模型检查点
- 位置: `{PROJECT_ROOT}\checkpoints\`
- 命名格式: `carbon_{city}_price_{seq_len}_{pred_len}`
- 包含文件: `best.pt`, `config.json`

## 常见问题

### 1. 启动失败：找不到模块
**解决方法**: 确保在项目根目录运行，且虚拟环境已激活。

### 2. 训练失败：数据文件不存在
**解决方法**: 先运行数据预处理功能，生成所需的 CSV 文件。

### 3. 预测失败：模型文件不存在
**解决方法**: 先完成模型训练，确保模型文件已保存。

### 4. 评估报告为空
**解决方法**: 确保已完成至少一次完整的训练和测试流程。

## 开发说明

### 添加新的模型类型

1. 在 `config.py` 的 `MODEL_CONFIG` 中添加模型配置
2. 在 `app.py` 的训练函数中添加模型创建逻辑
3. 在前端页面的模型选择下拉框中添加新模型选项

### 添加新的城市

1. 在 `config.py` 的 `CITIES` 列表中添加新城市
2. 确保数据文件中包含该城市的数据
3. 在前端页面的城市选择下拉框中添加新城市选项

## 注意事项

1. **路径编码**: 系统已配置 UTF-8 编码，确保数据文件编码正确
2. **虚拟环境**: 建议使用虚拟环境运行，避免依赖冲突
3. **模型加载**: 加载模型时确保模型结构与保存时一致
4. **评估指标**: 评估报告中的 pred_len 字段用于区分不同预测步长的结果

## 联系方式

如有问题，请联系开发人员。
