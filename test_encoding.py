import sys
import os

print(f"Python 版本: {sys.version}")
print(f"系统编码: {sys.getdefaultencoding()}")
print(f"终端编码: {sys.stdout.encoding}")
print(f"PYTHONUTF8: {os.environ.get('PYTHONUTF8')}")
print(f"PYTHONIOENCODING: {os.environ.get('PYTHONIOENCODING')}")

# 测试中文输出
print("测试中文输出：你好，世界！")