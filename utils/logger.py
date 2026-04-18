# coding=utf-8
"""
日志模块
"""
import logging
import os
import sys
from pathlib import Path

# 确保编码设置正确
if sys.platform == 'win32':
    # 确保环境变量被设置
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    
    # 重新配置标准输出和标准错误为 UTF-8 编码
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception as e:
        pass

# 获取项目根目录
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]

# 创建日志目录
log_dir = os.path.join(ROOT, 'logs')
os.makedirs(log_dir, exist_ok=True)

# 配置日志
logger = logging.getLogger('CarbonPricePrediction')
logger.setLevel(logging.DEBUG)

# 创建控制台处理器（使用 UTF-8 编码）
console_handler = logging.StreamHandler(stream=sys.stdout)
console_handler.setLevel(logging.INFO)
# 在 Windows 上使用 UTF-8 编码，与 app.py 保持一致
if sys.platform == 'win32':
    try:
        console_handler.stream.reconfigure(encoding='utf-8')
    except:
        pass
console_formatter = logging.Formatter(
    '%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
console_handler.setFormatter(console_formatter)

# 创建文件处理器
file_handler = logging.FileHandler(
    os.path.join(log_dir, 'system.log'),
    encoding='utf-8'
)
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
file_handler.setFormatter(file_formatter)

# 添加处理器
logger.addHandler(console_handler)
logger.addHandler(file_handler)

# 确保日志传播到根 logger
logger.propagate = True

# 导出 logger
__all__ = ['logger']
