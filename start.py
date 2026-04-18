#!/usr/bin/env python3
"""
启动脚本 - 确保编码设置正确
"""
import os
import sys
import subprocess

# 检查 Python 版本
if sys.version_info < (3, 7):
    print("错误：需要 Python 3.7 或更高版本")
    sys.exit(1)

# 获取项目根目录
FILE = os.path.abspath(__file__)
ROOT = os.path.dirname(FILE)

# 检查环境
print(f"当前目录：{os.getcwd()}")
print(f"项目根目录：{ROOT}")

# 确保依赖已安装
try:
    import flask
    import torch
    import pandas
    import numpy
    import sklearn
    print("✅ 依赖已安装")
except ImportError as e:
    print(f"❌ 缺少依赖：{e}")
    print("请运行: pip install -r requirements.txt")
    sys.exit(1)

# 设置编码环境变量
if sys.platform == 'win32':
    print("在 Windows 上设置编码环境...")
    # 使用 GBK 编码匹配终端默认编码
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONIOENCODING'] = 'gbk'
    os.environ['LANG'] = 'zh_CN.gbk'
    os.environ['LC_ALL'] = 'zh_CN.gbk'
    
    # 打印当前编码设置
    print(f"PYTHONUTF8: {os.environ.get('PYTHONUTF8')}")
    print(f"PYTHONIOENCODING: {os.environ.get('PYTHONIOENCODING')}")
    print(f"终端编码: {sys.stdout.encoding}")

# 启动 Web 应用
print("启动碳交易价格预测系统 Web 应用...")

# 直接执行 app.py
app_py = os.path.join(ROOT, 'web.bak', 'app.py')
if os.path.exists(app_py):
    print(f"执行: python {app_py}")
    subprocess.run([sys.executable, app_py], cwd=ROOT)
else:
    print(f"错误：{app_py} 不存在")
    sys.exit(1)