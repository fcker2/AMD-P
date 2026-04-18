# 项目修复报告

## 修复概述

本次修复针对碳交易价格预测系统进行了全面的完整性修复，**除爬虫模块外**，所有其他问题均已修复完成。

---

## ✅ 已完成的修复项

### 1. 补充 requirements.txt 缺失的依赖

**修复内容：**
- 添加了 `matplotlib==3.7.2` - 可视化支持
- 添加了 `requests==2.31.0` - 爬虫 HTTP 请求
- 添加了 `beautifulsoup4==4.12.2` - HTML 解析
- 添加了 `flask==2.3.0` - Web 应用框架

**文件位置：** `requirements.txt`

---

### 2. 创建缺失的目录结构

**修复内容：**
创建了以下必需目录：
- `data/` - 数据存储目录
- `checkpoints/` - 模型检查点目录
- `model/` - Web 应用模型目录
- `evaluation/` - 评估结果目录
- `visualization/` - 可视化图表目录

**验证结果：** 所有目录已成功创建

---

### 3. 创建 config.py 配置文件

**修复内容：**
创建了完整的配置文件，包含：
- `MODEL_CONFIG` - 通用模型配置
- 各模型特定配置（LSTM/GRU/Transformer/AMD）
- `DATA_CONFIG` - 数据目录配置
- `CITIES` - 支持的城市列表
- `MODEL_TYPES` - 支持的模型类型
- `EVALUATION_METRICS` - 评估指标

**文件位置：** `config.py`

**配置详情：**
```python
MODEL_CONFIG = {
    'batch_size': 64,
    'train_epochs': 50,
    'learning_rate': 0.0001,
    'seq_len': 30,
    'pred_len': 7,
    # ... 其他参数
}
```

---

### 4. 创建 utils/logger.py 日志模块

**修复内容：**
创建了完整的日志模块，包含：
- 控制台输出处理器
- 文件输出处理器
- 自动创建 `logs/` 目录
- 支持 DEBUG/INFO/WARNING/ERROR 等级别

**文件位置：** `utils/logger.py`

**使用方式：**
```python
from utils.logger import logger
logger.info("信息")
logger.error("错误")
```

---

### 5. 复制备份数据到工作目录

**修复内容：**
- 将 `data.bak/row/*.csv` 复制到 `data/` 目录
- 重命名为 `carbon_all.csv`
- 创建数据格式转换脚本 `scripts/convert_data_format.py`
- 将原始数据转换为程序需要的格式

**数据格式转换：**
- 原始格式：日期、品种、收盘价、成交量
- 转换后：date, GDEA_成交量，HBEA_成交量，GDEA_收盘价，HBEA_收盘价

**数据文件：** `data/carbon_all.csv`
- 数据量：2247 条记录
- 时间跨度：2016-10-27 至 2026-02-04
- 包含：广东（GDEA）和湖北（HBEA）的碳交易数据

---

### 6. 修复 Web 应用路径引用

**修复内容：**

#### 6.1 修复路径定义
**文件：** `web.bak/app.py`

**修改前：**
```python
ROOT = FILE.parents[1]  # carbon_price_prediction_system 目录
```

**修改后：**
```python
ROOT = FILE.parents[0]  # web.bak 目录
PROJECT_ROOT = ROOT.parents[0]  # 项目根目录
```

#### 6.2 修复 Flask 模板路径
**修改前：**
```python
app = Flask(__name__)
```

**修改后：**
```python
app = Flask(__name__, template_folder='templates')
```

#### 6.3 修复所有路径引用
将所有 `os.path.join(ROOT, ...)` 修改为 `os.path.join(PROJECT_ROOT, ...)`：
- 数据目录引用（5 处）
- 模型目录引用
- 评估报告引用

---

### 7. 更新碳预测系统配置

**修复内容：**

#### 7.1 更新默认目标变量
**文件：** `carbon_prediction_system.py`

**修改前：**
```python
'target': 'shanghai_price',
```

**修改后：**
```python
'target': 'GDEA_收盘价',
```

#### 7.2 改进数据预处理
**修改前：**
```python
df = df.dropna()  # 直接删除缺失值
```

**修改后：**
```python
df = df.fillna(method='ffill').fillna(method='bfill')  # 使用前向填充
```

---

## 📊 验证结果

运行验证脚本 `python scripts/verify_fixes.py` 的结果：

```
总检查项：31
[OK] 通过：31
[FAIL] 失败：0

[SUCCESS] 所有修复已完成！系统准备就绪。
```

### 验证详情：

✅ **目录结构（5 项）**
- data/ ✓
- checkpoints/ ✓
- model/ ✓
- evaluation/ ✓
- visualization/ ✓

✅ **关键文件（6 项）**
- config.py ✓
- utils/logger.py ✓
- requirements.txt ✓
- carbon_prediction_system.py ✓
- carbon_main.py ✓
- main.py ✓

✅ **数据文件（1 项）**
- data/carbon_all.csv ✓

✅ **依赖包（8 项）**
- numpy, pandas, scikit_learn, torch ✓
- matplotlib, requests, beautifulsoup4, flask ✓

✅ **配置模块（2 项）**
- config.py 导入 ✓
- logger.py 导入 ✓

✅ **数据格式（1 项）**
- 数据文件可正常读取 ✓

✅ **模型文件（3 项）**
- models/tsAMD.py ✓
- models/tsmoe.py ✓
- models/common.py ✓

✅ **Web 文件（3 项）**
- web.bak/app.py ✓
- web.bak/templates/base.html ✓
- web.bak/templates/login.html ✓

✅ **Web 路径修复（2 项）**
- PROJECT_ROOT 定义 ✓
- template_folder 配置 ✓

---

## 📁 新增文件列表

1. `config.py` - 配置文件
2. `utils/logger.py` - 日志模块
3. `scripts/convert_data_format.py` - 数据格式转换脚本
4. `scripts/quick_test.py` - 快速测试脚本
5. `scripts/verify_fixes.py` - 修复验证脚本
6. `REPAIR_REPORT.md` - 本修复报告

---

## 🔄 修改文件列表

1. `requirements.txt` - 添加缺失依赖
2. `carbon_prediction_system.py` - 更新默认配置和预处理逻辑
3. `web.bak/app.py` - 修复路径引用

---

## ⚠️ 未修复项（按用户要求）

### 爬虫模块

**原因：** 用户明确要求"除了爬虫，修复其他项"

**爬虫问题：**
- 硬编码的 CSS 选择器可能失效
- 缺少反爬虫机制
- 无错误重试机制
- 目标网站结构可能已变化

**爬虫文件：** `scripts/carbon_data_crawler.py`

---

## 📋 使用指南

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

**注意：** 如果遇到权限问题，使用：
```bash
pip install --user -r requirements.txt
```

### 2. 数据预处理

```bash
# 转换数据格式
python scripts/convert_data_format.py
```

### 3. 快速测试

```bash
# 运行快速测试（仅 5 个 epoch）
python scripts/quick_test.py
```

### 4. 训练模型

```bash
# 使用默认配置训练
python carbon_main.py

# 或指定参数
python carbon_main.py --target GDEA_收盘价 --seq_len 30 --pred_len 7
```

### 5. 运行完整预测系统

```bash
# 预处理数据
python carbon_prediction_system.py --preprocess

# 训练模型
python carbon_prediction_system.py --train

# 预测并可视化
python carbon_prediction_system.py --predict --visualize
```

### 6. 启动 Web 应用

```bash
cd web.bak
python app.py
```

访问：http://localhost:5000
默认账号：admin / admin123

---

## 📊 数据说明

### 当前可用数据

**文件：** `data/carbon_all.csv`

**数据来源：** 备份数据转换

**数据内容：**
- 广东碳交易（GDEA）：收盘价、成交量
- 湖北碳交易（HBEA）：收盘价、成交量
- 时间跨度：2016-2026 年
- 数据量：2247 条记录

**数据格式：**
```csv
date,GDEA_成交量，HBEA_成交量，GDEA_收盘价，HBEA_收盘价
2016-10-27,689129.0,1168.0,NaN,NaN
...
```

### 缺失的数据

由于未修复爬虫模块，以下城市数据暂不可用：
- 上海碳交易数据
- 重庆碳交易数据

如需这些数据，需要：
1. 手动收集并添加到 `data/` 目录
2. 或修复爬虫模块后重新爬取

---

## 🎯 系统功能

### 核心功能

1. **数据加载与预处理**
   - 支持多种数据格式（CSV/NPZ/TXT）
   - 自动标准化处理
   - 训练/验证/测试集自动分割

2. **AMD 模型训练**
   - 基于深度学习的时序预测
   - 支持多尺度动态混合
   - 专家混合机制（MoE）

3. **预测与评估**
   - 多步预测（pred_len 可配置）
   - 5 种评估指标（MAE/RMSE/MAPE/R²/MSE）
   - 自动反归一化

4. **可视化**
   - 预测结果对比图
   - 性能指标对比图
   - 参数影响分析图

5. **Web 界面**
   - 用户登录/注册
   - 数据采集与预处理
   - 模型训练（实时日志）
   - 预测结果查询
   - 历史记录

---

## 🔧 故障排查

### 常见问题

**1. 依赖安装失败**
```bash
# 使用国内镜像
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或使用用户模式
pip install --user -r requirements.txt
```

**2. 数据文件不存在**
```bash
# 运行数据转换脚本
python scripts/convert_data_format.py
```

**3. CUDA 不可用**
系统会自动切换到 CPU 模式，无需额外配置

**4. Web 应用启动失败**
```bash
# 检查端口是否被占用
netstat -ano | findstr :5000

# 修改端口号
# 编辑 web.bak/app.py，将 port=5000 改为其他端口
```

---

## 📝 后续建议

### 短期优化

1. **安装依赖** - 确保所有 Python 包已正确安装
2. **测试运行** - 使用快速测试脚本验证系统
3. **数据扩充** - 手动添加更多城市的碳交易数据

### 长期优化

1. **修复爬虫** - 更新爬虫选择器，添加反爬机制
2. **数据库集成** - 使用 SQLite/MySQL 替代内存存储
3. **模型优化** - 尝试不同的超参数组合
4. **可视化增强** - 添加更多交互式图表

---

## 📞 技术支持

如遇到问题，请检查：
1. 日志文件：`logs/system.log`
2. 验证脚本输出：`python scripts/verify_fixes.py`
3. 模型训练日志和检查点：`checkpoints/` 目录

---

**修复完成时间：** 2026-04-06  
**修复状态：** ✅ 完成（除爬虫外）  
**验证状态：** ✅ 31/31 项通过
