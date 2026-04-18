# coding=utf-8
"""
系统修复验证脚本
检查所有修复是否到位
"""
import os
import sys
from pathlib import Path

print("="*60)
print("碳交易价格预测系统 - 修复验证")
print("="*60)

ROOT = Path(__file__).parents[1]

# 检查项列表
checks = []

# 1. 检查目录结构
print("\n1. 检查目录结构...")
required_dirs = ['data', 'checkpoints', 'model', 'evaluation', 'visualization']
for dir_name in required_dirs:
    dir_path = os.path.join(ROOT, dir_name)
    exists = os.path.exists(dir_path)
    status = "[OK]" if exists else "[FAIL]"
    print(f"  {status} {dir_name}/")
    checks.append(('目录：' + dir_name, exists))

# 2. 检查关键文件
print("\n2. 检查关键文件...")
required_files = [
    'config.py',
    'utils/logger.py',
    'requirements.txt',
    'carbon_prediction_system.py',
    'carbon_main.py',
    'main.py'
]
for file_name in required_files:
    file_path = os.path.join(ROOT, file_name)
    exists = os.path.exists(file_path)
    status = "[OK]" if exists else "[FAIL]"
    print(f"  {status} {file_name}")
    checks.append(('文件：' + file_name, exists))

# 3. 检查数据文件
print("\n3. 检查数据文件...")
data_file = os.path.join(ROOT, 'data', 'carbon_all.csv')
exists = os.path.exists(data_file)
status = "[OK]" if exists else "[FAIL]"
print(f"  {status} data/carbon_all.csv")
checks.append(('数据文件', exists))

# 4. 检查 requirements.txt 内容
print("\n4. 检查 requirements.txt 依赖...")
required_packages = [
    'numpy', 'pandas', 'scikit_learn', 'torch',
    'matplotlib', 'requests', 'beautifulsoup4', 'flask'
]
with open(os.path.join(ROOT, 'requirements.txt'), 'r', encoding='utf-8') as f:
    requirements_content = f.read().lower()

for package in required_packages:
    exists = package.lower().replace('_', '-') in requirements_content.replace('_', '-')
    status = "[OK]" if exists else "[FAIL]"
    print(f"  {status} {package}")
    checks.append(('依赖：' + package, exists))

# 5. 检查 config.py 内容
print("\n5. 检查 config.py 配置...")
try:
    sys.path.insert(0, str(ROOT))
    from config import MODEL_CONFIG, DATA_CONFIG, CITIES, MODEL_TYPES
    print("  [OK] config.py 可正常导入")
    print(f"    - 支持城市：{CITIES}")
    print(f"    - 支持模型：{MODEL_TYPES}")
    checks.append(('config.py 导入', True))
except Exception as e:
    print(f"  [FAIL] config.py 导入失败：{e}")
    checks.append(('config.py 导入', False))

# 6. 检查 utils/logger.py
print("\n6. 检查 utils/logger.py...")
try:
    from utils.logger import logger
    print("  [OK] logger 模块可正常导入")
    logger.info("日志模块测试成功")
    checks.append(('logger.py 导入', True))
except Exception as e:
    print(f"  [FAIL] logger 模块导入失败：{e}")
    checks.append(('logger.py 导入', False))

# 7. 检查数据文件格式
print("\n7. 检查数据文件格式...")
try:
    import pandas as pd
    df = pd.read_csv(data_file)
    print(f"  [OK] 数据文件可正常读取")
    print(f"    - 形状：{df.shape}")
    print(f"    - 列名：{df.columns.tolist()}")
    checks.append(('数据文件格式', True))
except Exception as e:
    print(f"  [FAIL] 数据文件读取失败：{e}")
    checks.append(('数据文件格式', False))

# 8. 检查模型定义
print("\n8. 检查模型定义...")
model_files = [
    'models/tsAMD.py',
    'models/tsmoe.py',
    'models/common.py'
]
for file_name in model_files:
    file_path = os.path.join(ROOT, file_name)
    exists = os.path.exists(file_path)
    status = "[OK]" if exists else "[FAIL]"
    print(f"  {status} {file_name}")
    checks.append(('模型文件：' + file_name, exists))

# 9. 检查 Web 应用修复
print("\n9. 检查 Web 应用文件...")
web_files = [
    'web.bak/app.py',
    'web.bak/templates/base.html',
    'web.bak/templates/login.html'
]
for file_name in web_files:
    file_path = os.path.join(ROOT, file_name)
    exists = os.path.exists(file_path)
    status = "[OK]" if exists else "[FAIL]"
    print(f"  {status} {file_name}")
    checks.append(('Web 文件：' + file_name, exists))

# 检查 app.py 中的路径修复
print("\n10. 检查 Web 应用路径修复...")
try:
    with open(os.path.join(ROOT, 'web.bak', 'app.py'), 'r', encoding='utf-8') as f:
        app_content = f.read()
    
    has_project_root = 'PROJECT_ROOT' in app_content
    has_template_folder = 'template_folder' in app_content
    
    status = "[OK]" if has_project_root else "[FAIL]"
    print(f"  {status} PROJECT_ROOT 路径定义")
    checks.append(('PROJECT_ROOT 定义', has_project_root))
    
    status = "[OK]" if has_template_folder else "[FAIL]"
    print(f"  {status} template_folder 配置")
    checks.append(('template_folder 配置', has_template_folder))
except Exception as e:
    print(f"  ✗ 检查失败：{e}")
    checks.append(('Web 路径修复', False))

# 总结
print("\n" + "="*60)
print("修复验证总结")
print("="*60)

total = len(checks)
passed = sum(1 for _, result in checks if result)
failed = total - passed

print(f"\n总检查项：{total}")
print(f"[OK] 通过：{passed}")
print(f"[FAIL] 失败：{failed}")

if failed == 0:
    print("\n[SUCCESS] 所有修复已完成！系统准备就绪。")
    print("\n下一步操作：")
    print("1. 确保已安装所有依赖：pip install -r requirements.txt")
    print("2. 运行快速测试：python scripts/quick_test.py")
    print("3. 训练模型：python carbon_main.py")
    print("4. 启动 Web 应用：cd web.bak && python app.py")
else:
    print(f"\n[WARNING] 有 {failed} 项检查未通过，请检查上述输出。")

print("\n" + "="*60)

# 导出结果
sys.exit(0 if failed == 0 else 1)
