"""
碳交易价格预测系统 - Web 应用主入口
"""
import os
import sys

# 强制设置编码环境变量（必须在所有导入之前）
if sys.platform == 'win32':
    # 使用 UTF-8 编码，让 Python 内部使用 UTF-8
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    
    # 使用 Windows API 设置控制台为 UTF-8 编码
    try:
        import ctypes
        # 设置控制台输入编码为 UTF-8
        ctypes.windll.kernel32.SetConsoleCP(65001)
        # 设置控制台输出编码为 UTF-8
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        print("已设置控制台编码为 UTF-8")
    except Exception as e:
        print(f"设置控制台编码时出错：{e}")

# 打印编码信息以便调试
print(f"Python 版本: {sys.version}")
print(f"系统编码: {sys.getdefaultencoding()}")
print(f"终端编码: {sys.stdout.encoding}")
print(f"PYTHONUTF8: {os.environ.get('PYTHONUTF8')}")
print(f"PYTHONIOENCODING: {os.environ.get('PYTHONIOENCODING')}")

# 在设置编码后再导入其他模块
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash, g
from functools import wraps
import json
from pathlib import Path
import threading
import queue
import time
import logging

# 添加项目根目录到路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # web.bak 目录
PROJECT_ROOT = ROOT.parents[0]  # 项目根目录
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from utils.logger import logger
from config import MODEL_CONFIG

# 配置 Flask 应用
app = Flask(__name__,
            template_folder='templates',
            static_folder='static')
app.secret_key = 'carbon_price_prediction_system_secret_key_2026'

# 使用自定义的 logger（已配置好控制台和文件输出）
# 确保 Flask 的 app.logger 也使用相同的处理器
from utils.logger import logger as custom_logger

# 将自定义 logger 的处理器添加到 Flask app.logger
app.logger.setLevel(logging.INFO)
for handler in custom_logger.handlers:
    if handler not in app.logger.handlers:
        app.logger.addHandler(handler)

# 配置 werkzeug 的日志（HTTP 请求日志）
werkzeug_log = logging.getLogger('werkzeug')
werkzeug_log.setLevel(logging.INFO)

# 确保 werkzeug 使用我们的处理器
for handler in custom_logger.handlers:
    if handler not in werkzeug_log.handlers:
        werkzeug_log.addHandler(handler)

# 强制设置 werkzeug 日志输出格式
werkzeug_log.propagate = False

# 启动日志
logger.info("启动碳交易价格预测系统 Web 应用...")

# 启用 Flask 的 debug 模式
app.debug = True

# 用户数据库
USERS_DB = {
    'admin': 'admin123',
    'user1': 'user123'
}

# 训练状态管理
training_status = {
    'is_training': False,
    'current_model': None,
    'current_city': None,
    'logs': queue.Queue(),
    'progress': 0
}

@app.before_request
def before_request():
    """请求前处理"""
    g.start_time = time.time()
    # 输出到 stdout
    import sys
    print("=== 请求开始 ===", file=sys.stdout, flush=True)
    print(f"{request.method} | {request.path}", file=sys.stdout, flush=True)
    
    logger.info(f"=== 请求开始 ===")
    logger.info(f"{request.method} | {request.path}")
    if request.args:
        logger.info(f"请求参数：{dict(request.args)}")
    if request.is_json:
        logger.info(f"JSON 数据：{request.get_json(silent=True)}")
    if session.get('username'):
        logger.info(f"用户：{session.get('username')}")

@app.after_request
def after_request(response):
    """请求后处理"""
    if hasattr(g, 'start_time'):
        elapsed = time.time() - g.start_time
        logger.info(f"响应状态：{response.status} | 耗时：{elapsed:.4f}秒")
    logger.info(f"=== 请求结束 ===\n")
    return response

def login_required(f):
    """登录装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            flash('请先登录', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    """首页"""
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """登录页面"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username in USERS_DB and USERS_DB[username] == password:
            session['username'] = username
            logger.info(f"用户登录：{username}")
            flash('登录成功', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('用户名或密码错误', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    """登出"""
    session.pop('username', None)
    flash('已登出', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    """控制面板"""
    logger.info("用户访问【控制面板】页面")
    return render_template('dashboard.html')

@app.route('/data_collection')
@login_required
def data_collection():
    """数据采集与预处理页面"""
    logger.info("用户访问【数据采集与预处理】页面")
    return render_template('data_collection.html')

@app.route('/model_training')
@login_required
def model_training():
    """模型训练页面"""
    logger.info("用户访问【模型训练】页面")
    # 传递支持的城市和模型类型
    cities = ['guangdong', 'hubei']
    model_types = ['amd']
    return render_template('model_training.html', cities=cities, model_types=model_types)

@app.route('/prediction_results')
@login_required
def prediction_results():
    """预测结果查询页面"""
    logger.info("用户访问【预测结果查询】页面")
    # 传递支持的城市和模型类型
    cities = ['guangdong', 'hubei']
    model_types = ['amd']
    return render_template('prediction_results.html', cities=cities, model_types=model_types)

@app.route('/history')
@login_required
def history():
    """历史记录页面"""
    logger.info("用户访问【历史记录】页面")
    return render_template('history.html')

@app.route('/api/scan_folder', methods=['POST'])
@login_required
def scan_folder():
    """扫描文件夹"""
    try:
        data = request.get_json()
        folder_path = data.get('folder_path', '')
        logger.info(f"扫描文件夹：{folder_path}")
        
        if not folder_path or not os.path.exists(folder_path):
            logger.warning(f"文件夹不存在：{folder_path}")
            return jsonify({
                'success': False,
                'message': f'文件夹不存在：{folder_path}'
            })
        
        csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
        logger.info(f"找到 {len(csv_files)} 个 CSV 文件：{csv_files}")
        
        return jsonify({
            'success': True,
            'files': csv_files
        })
    except Exception as e:
        logger.error(f"扫描文件夹失败：{e}")
        return jsonify({
            'success': False,
            'message': str(e)
        })

@app.route('/api/process_data', methods=['POST'])
@login_required
def process_data():
    """处理数据文件"""
    try:
        data = request.get_json()
        folder_path = data.get('folder_path', '')
        file_name = data.get('file_name', '')
        logger.info(f"处理数据文件：folder_path={folder_path}, file_name={file_name}")

        if not file_name:
            logger.warning("未选择文件")
            return jsonify({
                'success': False,
                'message': '请选择文件'
            })

        file_path = os.path.join(folder_path, file_name)
        if not os.path.exists(file_path):
            logger.warning(f"文件不存在：{file_path}")
            return jsonify({
                'success': False,
                'message': f'文件不存在：{file_path}'
            })

        # 读取并处理数据
        import pandas as pd
        df = pd.read_csv(file_path)
        logger.info(f"读取数据形状：{df.shape}")
        logger.info(f"数据列：{list(df.columns)}")

        # 处理日期列
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            logger.info(f"日期范围：{df['date'].min()} 到 {df['date'].max()}")

        # 生成数据预览信息
        preview_data = {
            'rows': len(df),
            'columns': len(df.columns),
            'date_range': [str(df['date'].min()), str(df['date'].max())] if 'date' in df.columns else [],
            'column_names': list(df.columns),
            'numeric_stats': {}
        }

        # 计算数值列的统计信息
        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols:
            preview_data['numeric_stats'][col] = {
                'mean': round(float(df[col].mean()), 4) if not df[col].isna().all() else 0,
                'std': round(float(df[col].std()), 4) if not df[col].isna().all() else 0,
                'min': round(float(df[col].min()), 4) if not df[col].isna().all() else 0,
                'max': round(float(df[col].max()), 4) if not df[col].isna().all() else 0
            }

        # 取前10行数据用于预览
        preview_df = df.head(10).copy()
        if 'date' in preview_df.columns:
            preview_df['date'] = preview_df['date'].astype(str)
        
        # 替换 NaN 值为 None，以便在 JSON 中正确序列化
        preview_data['preview_rows'] = preview_df.replace({float('nan'): None, 'nan': None}).to_dict('records')

        # 保存处理后的数据
        processed_file = os.path.join(PROJECT_ROOT, 'data', 'carbon_all_processed.csv')
        os.makedirs(os.path.dirname(processed_file), exist_ok=True)
        df.to_csv(processed_file, index=False, encoding='utf-8')

        logger.info(f"数据处理完成，已保存到：{processed_file}")
        logger.info(f"处理后数据形状：{df.shape}")

        return jsonify({
            'success': True,
            'message': f'数据处理完成，已保存到：{processed_file}',
            'preview': preview_data
        })
    except Exception as e:
        logger.error(f"数据处理失败：{e}")
        return jsonify({
            'success': False,
            'message': str(e)
        })

@app.route('/api/train_model', methods=['POST'])
@login_required
def train_model():
    """训练模型"""
    try:
        data = request.get_json()
        model_type = data.get('model_type', 'amd')
        city = data.get('city', 'guangdong')
        task_type = data.get('task_type', 'short')  # 新增任务类型参数
        epochs = int(data.get('epochs', MODEL_CONFIG['train_epochs']))
        
        logger.info(f"开始训练请求：model={model_type}, city={city}, epochs={epochs}")
        
        # 验证模型类型和城市
        if model_type not in ['amd']:
            logger.warning(f"不支持的模型类型：{model_type}")
            return jsonify({
                'success': False,
                'message': f'不支持的模型类型：{model_type}，仅支持 amd'
            }), 400
        
        if city not in ['guangdong', 'hubei']:
            logger.warning(f"不支持的城市：{city}")
            return jsonify({
                'success': False,
                'message': f'不支持的城市：{city}，仅支持 guangdong, hubei'
            }), 400
        
        # 设置训练状态
        training_status['is_training'] = True
        training_status['current_model'] = model_type
        training_status['current_city'] = city
        training_status['logs'] = queue.Queue()
        training_status['progress'] = 0
        
        logger.info(f"训练状态已初始化")
        
        def log_message(msg):
            training_status['logs'].put(msg)
            logger.info(f"[训练日志] {msg}")

        def progress_callback(progress_info):
            training_status['progress'] = progress_info['progress']
            training_status['logs'].put(f"Epoch {progress_info['epoch']}/{progress_info['total_epochs']}: "
                                       f"train_loss={progress_info['train_loss']:.4f}, "
                                       f"val_loss={progress_info['val_loss']:.4f}, "
                                       f"val_mae={progress_info['val_mae']:.4f}")
        
        def train_thread():
            try:
                log_message(f"开始训练 {city} 城市的 {model_type} 模型，任务类型：{task_type}...")
                
                # 使用 carbon_prediction_system 进行训练
                sys.path.insert(0, str(PROJECT_ROOT))
                from carbon_prediction_system import CarbonPredictionSystem
                
                # 配置训练参数
                if task_type == 'short':
                    # 短期预测配置
                    config = {
                        'data_file': os.path.join(PROJECT_ROOT, 'data', 'carbon_all_processed_short.csv'),
                        'target': 'GDEA_收盘价' if city == 'guangdong' else 'HBEA_收盘价',
                        'feature_type': 'MS',  # 多变量预测单变量
                        'seq_len': 96,  # 输入过去96天
                        'pred_len': 7,   # 预测未来7天
                        'batch_size': 64,
                        'train_epochs': epochs,
                        'learning_rate': 0.0001,
                        'seed': 2024,
                        'n_block': 2,
                        'patch': 8,
                        'mix_layer_num': 3,
                        'mix_layer_scale': 2,
                        'dropout': 0.1,
                        'alpha': 0.5,
                        'norm': True,
                        'layernorm': True,
                        'task_type': 'short'
                    }
                else:
                    # 长期预测配置
                    config = {
                        'data_file': os.path.join(PROJECT_ROOT, 'data', 'carbon_all_processed_long.csv'),
                        'target': 'GDEA_收盘价' if city == 'guangdong' else 'HBEA_收盘价',
                        'feature_type': 'MS',  # 多变量预测单变量
                        'seq_len': 20,   # 输入过去20根周线
                        'pred_len': 12,  # 预测未来12根周线
                        'batch_size': 64,
                        'train_epochs': epochs,
                        'learning_rate': 0.0001,
                        'seed': 2024,
                        'n_block': 2,
                        'patch': 8,
                        'mix_layer_num': 3,
                        'mix_layer_scale': 2,
                        'dropout': 0.1,
                        'alpha': 0.5,
                        'norm': True,
                        'layernorm': True,
                        'task_type': 'long'
                    }
                
                log_message(f"训练配置：{config}")
                log_message(f"训练数据文件：{config['data_file']}")
                log_message(f"目标列：{config['target']}")
                
                # 确保数据文件存在
                if not os.path.exists(config['data_file']):
                    log_message(f"❌ 数据文件不存在：{config['data_file']}")
                    log_message("请先在【数据采集与预处理】页面处理数据")
                    training_status['is_training'] = False
                    training_status['progress'] = 100
                    return
                
                # 训练模型
                system = CarbonPredictionSystem(config, progress_callback=progress_callback)
                
                log_message("初始化训练系统...")
                model_path = system.train_model()
                
                model_copy_success = False
                test_success = False
                
                if model_path:
                    log_message(f"训练完成！模型保存到：{model_path}")
                    
                    # 将模型复制到对应城市目录，区分任务类型
                    target_dir = os.path.join(PROJECT_ROOT, 'model', city, task_type)
                    os.makedirs(target_dir, exist_ok=True)
                    target_path = os.path.join(target_dir, 'amd_model.pt')
                    
                    import shutil
                    # model_path 是目录，需要复制其中的 best.pt 文件
                    best_model_file = os.path.join(model_path, 'best.pt')
                    if os.path.exists(best_model_file):
                        shutil.copy2(best_model_file, target_path)
                        log_message(f"模型已复制到：{target_path}")
                        model_copy_success = True
                    else:
                        log_message(f"警告：模型文件不存在：{best_model_file}")
                        test_success = False
                else:
                    log_message("训练失败：未生成模型文件")
                    test_success = False
                
                # 模型复制成功后，生成测试数据和评估报告
                if model_copy_success:
                    try:
                        # 生成并保存测试数据
                        log_message("生成测试数据...")
                        test_success = False
                        import torch
                        import numpy as np
                        from torch.utils.data import DataLoader, TensorDataset
                        
                        # 加载处理后的数据
                        import pandas as pd
                        from sklearn.preprocessing import StandardScaler
                        
                        df = pd.read_csv(config['data_file'])
                        df = df.set_index('date').sort_index()
                        
                        # 获取目标索引和特征数量
                        target_idx = df.columns.get_loc(config['target'])
                        n_feature = df.shape[1]
                        
                        # 数据分割（与 CustomDataLoader 保持一致）
                        n = len(df)
                        train_end = int(n * 0.7)
                        val_end = n - int(n * 0.15)  # 与训练时保持一致（85% 位置）
                        
                        # 训练集（与训练时保持一致）
                        train_df = df[:train_end]
                        
                        # 验证集（用于评估，与训练时的验证集一致）
                        val_df = df[train_end - config['seq_len']: val_end]
                        
                        # 标准化（与训练时保持一致）
                        scaler = StandardScaler()
                        scaler.fit(train_df.values)
                        
                        # 对验证集进行标准化
                        val_data = scaler.transform(val_df.values)
                        
                        # 生成序列样本
                        X_test_list = []
                        y_test_list = []
                        
                        for i in range(len(val_data) - config['seq_len'] - config['pred_len'] + 1):
                            x = val_data[i: i + config['seq_len']]
                            y = val_data[i + config['seq_len']: i + config['seq_len'] + config['pred_len'], target_idx:target_idx+1]
                            X_test_list.append(x)
                            y_test_list.append(y)
                        
                        X_test = np.array(X_test_list, dtype=np.float32)
                        y_test = np.array(y_test_list, dtype=np.float32)
                        
                        # 保存测试数据
                        test_dir = os.path.join(PROJECT_ROOT, 'data', 'model_input', city)
                        os.makedirs(test_dir, exist_ok=True)
                        
                        np.save(os.path.join(test_dir, 'X_test.npy'), X_test)
                        np.save(os.path.join(test_dir, 'y_test.npy'), y_test)
                        
                        log_message(f"验证数据已保存到：{test_dir}")
                        log_message(f"验证数据形状：X_test={X_test.shape}, y_test={y_test.shape}")
                        log_message(f"验证集数据范围：索引 {train_end - config['seq_len']} 到 {val_end}")
                        test_success = True
                        
                        # 生成评估报告
                        log_message("生成评估报告...")
                        try:
                            # 加载模型进行预测
                            import torch
                            import numpy as np
                            
                            # 从 checkpoint 目录加载配置
                            # 尝试不同的路径格式
                            checkpoint_dirs = [
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city.lower()}_price_{config["seq_len"]}_{config["pred_len"]}'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city.lower()}_price_short_{config["seq_len"]}_{config["pred_len"]}'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city.lower()}_price_long_{config["seq_len"]}_{config["pred_len"]}'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city}_price_{config["seq_len"]}_{config["pred_len"]}'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city}_price_short_{config["seq_len"]}_{config["pred_len"]}'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city}_price_long_{config["seq_len"]}_{config["pred_len"]}')
                            ]
                            
                            train_config = None
                            for checkpoint_dir in checkpoint_dirs:
                                config_file = os.path.join(checkpoint_dir, 'config.json')
                                if os.path.exists(config_file):
                                    with open(config_file, 'r') as f:
                                        train_config = json.load(f)
                                    log_message(f"从 checkpoint 加载配置：{train_config}")
                                    break
                            
                            if not train_config:
                                log_message(f"警告：配置文件不存在，使用默认配置")
                            
                            # 加载模型
                            model_files = [
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city.lower()}_price_{config["seq_len"]}_{config["pred_len"]}', 'best.pt'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city.lower()}_price_short_{config["seq_len"]}_{config["pred_len"]}', 'best.pt'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city.lower()}_price_long_{config["seq_len"]}_{config["pred_len"]}', 'best.pt'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city}_price_{config["seq_len"]}_{config["pred_len"]}', 'best.pt'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city}_price_short_{config["seq_len"]}_{config["pred_len"]}', 'best.pt'),
                                os.path.join(PROJECT_ROOT, 'checkpoints', f'carbon_{city}_price_long_{config["seq_len"]}_{config["pred_len"]}', 'best.pt'),
                                os.path.join(PROJECT_ROOT, 'model', city, f'{model_type}_model.pt')
                            ]
                            
                            model_file = None
                            for mf in model_files:
                                if os.path.exists(mf):
                                    model_file = mf
                                    break
                            
                            if model_file:
                                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                                
                                from models.tsAMD import AMD
                                
                                # 使用训练时的配置创建模型
                                if train_config:
                                    model = AMD(
                                        input_shape=(train_config['seq_len'], X_test.shape[2]),  # (seq_len, feature_num)
                                        pred_len=train_config['pred_len'],
                                        dropout=train_config.get('dropout', 0.1),
                                        n_block=train_config.get('n_block', 1),
                                        patch=train_config.get('patch', 8),
                                        k=train_config.get('mix_layer_num', 2),
                                        c=train_config.get('mix_layer_scale', 2),
                                        alpha=train_config.get('alpha', 0.1),
                                        target_slice=slice(0, None),  # 训练时使用的是 slice(0, None)
                                        norm=train_config.get('norm', True),
                                        layernorm=train_config.get('layernorm', True)
                                    ).to(device)
                                else:
                                    # 使用默认配置
                                    from config import MODEL_CONFIG
                                    model_config = MODEL_CONFIG['amd'].copy()
                                    model_config['seq_len'] = X_test.shape[1]
                                    model_config['pred_len'] = y_test.shape[1]
                                    
                                    model = AMD(
                                        input_shape=(model_config['seq_len'], X_test.shape[2]),
                                        pred_len=model_config['pred_len'],
                                        dropout=model_config.get('dropout', 0.1),
                                        n_block=model_config.get('n_block', 1),
                                        patch=model_config.get('patch', 8),
                                        k=model_config.get('mix_layer_num', 2),
                                        c=model_config.get('mix_layer_scale', 2),
                                        alpha=model_config.get('alpha', 0.1),
                                        target_slice=None,
                                        norm=model_config.get('norm', True),
                                        layernorm=model_config.get('layernorm', True)
                                    ).to(device)
                                
                                model.load_state_dict(torch.load(model_file))
                                model.eval()
                                
                                # 进行预测
                                predictions = []
                                actuals = []
                                
                                with torch.no_grad():
                                    for i in range(len(X_test)):
                                        x = torch.FloatTensor(X_test[i:i+1]).to(device)
                                        output, moe_loss = model(x)  # AMD 返回 (output, moe_loss) 元组
                                        # output shape: (1, pred_len, feature_num)，只取最后一个特征（目标特征）
                                        # 使用 squeeze 去除维度为 1 的维度
                                        output_np = output.cpu().numpy()[0]  # (pred_len, feature_num)
                                        predictions.append(output_np[:, -1])  # (pred_len,)
                                        actuals.append(y_test[i, :, 0])  # (pred_len,)
                                
                                predictions = np.array(predictions)  # (n_samples, pred_len)
                                actuals = np.array(actuals)  # (n_samples, pred_len)
                                
                                log_message(f"预测数组形状：predictions={predictions.shape}, actuals={actuals.shape}")
                                log_message(f"predictions 范围（归一化）：[{predictions.min():.4f}, {predictions.max():.4f}]")
                                log_message(f"actuals 范围（归一化）：[{actuals.min():.4f}, {actuals.max():.4f}]")
                                
                                # 反归一化用于计算 MAPE 和 R²
                                n_samples = predictions.shape[0]
                                pred_len = predictions.shape[1]
                                
                                # 创建完整的特征矩阵用于反归一化，与预测查询时保持一致
                                predictions_full = np.zeros((n_samples * pred_len, n_feature), dtype=np.float32)
                                actuals_full = np.zeros((n_samples * pred_len, n_feature), dtype=np.float32)
                                
                                # 将预测值和实际值放到正确的位置
                                predictions_full[:, target_idx] = predictions.flatten()
                                actuals_full[:, target_idx] = actuals.flatten()
                                
                                # 反归一化
                                predictions_inv = scaler.inverse_transform(predictions_full)[:, target_idx].reshape(n_samples, pred_len)
                                actuals_inv = scaler.inverse_transform(actuals_full)[:, target_idx].reshape(n_samples, pred_len)
                                
                                log_message(f"反归一化后范围：predictions[{predictions_inv.min():.2f}, {predictions_inv.max():.2f}], actuals[{actuals_inv.min():.2f}, {actuals_inv.max():.2f}]")
                                log_message(f"使用归一化值计算 MAE/RMSE，使用反归一化值计算 MAPE/R²")
                                
                                # 诊断：检查前 5 个样本的预测和实际值对比
                                log_message("=== 前 5 个样本对比 (反归一化) ===")
                                for i in range(min(5, len(predictions_inv))):
                                    log_message(f"样本{i}: 预测={predictions_inv[i, 0]:.2f}, 实际={actuals_inv[i, 0]:.2f}, 误差={abs(predictions_inv[i, 0] - actuals_inv[i, 0]):.2f}")
                                
                                # 诊断：检查预测均值和实际均值
                                log_message(f"预测均值：{predictions_inv[:, 0].mean():.2f}, 实际均值：{actuals_inv[:, 0].mean():.2f}")
                                log_message(f"预测标准差：{predictions_inv[:, 0].std():.2f}, 实际标准差：{actuals_inv[:, 0].std():.2f}")
                                log_message(f"预测中位数：{np.median(predictions_inv[:, 0]):.2f}, 实际中位数：{np.median(actuals_inv[:, 0]):.2f}")
                                log_message(f"预测最小值：{predictions_inv[:, 0].min():.2f}, 实际最小值：{actuals_inv[:, 0].min():.2f}")
                                log_message(f"预测最大值：{predictions_inv[:, 0].max():.2f}, 实际最大值：{actuals_inv[:, 0].max():.2f}")
                                
                                # 计算评估指标
                                from sklearn.metrics import mean_absolute_error, mean_squared_error
                                
                                # 所有指标都使用反归一化值（更有意义）
                                # 使用所有时间步的数据进行计算，与预测查询时保持一致
                                mae = np.mean(np.abs(predictions_inv - actuals_inv))
                                rmse = np.sqrt(np.mean((predictions_inv - actuals_inv) ** 2))
                                
                                # 只对正值计算 MAPE
                                mask = actuals_inv > 0
                                if mask.sum() > 0:
                                    mape = np.mean(np.abs((actuals_inv[mask] - predictions_inv[mask]) / actuals_inv[mask])) * 100
                                else:
                                    mape = 0
                                
                                # R²
                                ss_res = np.sum((actuals_inv - predictions_inv) ** 2)
                                ss_tot = np.sum((actuals_inv - np.mean(actuals_inv)) ** 2)
                                r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                                
                                log_message(f"=== 评估指标计算 ===")
                                log_message(f"SS_res (残差平方和): {ss_res:.2f}")
                                log_message(f"SS_tot (总平方和): {ss_tot:.2f}")
                                log_message(f"R² = 1 - (SS_res / SS_tot) = 1 - ({ss_res:.2f} / {ss_tot:.2f}) = {r2:.4f}")
                                
                                # 保存评估报告
                                eval_dir = os.path.join(PROJECT_ROOT, 'evaluation')
                                os.makedirs(eval_dir, exist_ok=True)
                                report_path = os.path.join(eval_dir, 'evaluation_report.csv')
                                
                                import pandas as pd
                                
                                # 读取已有报告或创建新的
                                if os.path.exists(report_path):
                                    df = pd.read_csv(report_path)
                                    # 删除同城市同模型同预测步长的旧记录
                                    if 'pred_len' in df.columns:
                                        df = df[~((df['city'] == city) & (df['model'] == model_type) & (df['pred_len'] == config['pred_len']))]
                                    else:
                                        # 旧版本报告，删除同城市同模型的记录
                                        df = df[~((df['city'] == city) & (df['model'] == model_type))]
                                else:
                                    df = pd.DataFrame(columns=['city', 'model', 'pred_len', 'MAE', 'RMSE', 'MAPE', 'R2'])
                                
                                # 添加新记录
                                new_row = pd.DataFrame([{
                                    'city': city,
                                    'model': model_type,
                                    'pred_len': config['pred_len'],
                                    'MAE': round(mae, 4),
                                    'RMSE': round(rmse, 4),
                                    'MAPE': round(mape, 4),
                                    'R2': round(r2, 4)
                                }])
                                
                                df = pd.concat([df, new_row], ignore_index=True)
                                df.to_csv(report_path, index=False)
                                
                                log_message(f"评估报告已保存到：{report_path}")
                                log_message(f"评估指标 - MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}%, R²: {r2:.4f}")
                        except Exception as e:
                            log_message(f"生成评估报告失败：{str(e)}")
                            logger.error(f"生成评估报告失败：{e}")
                            import traceback
                            traceback.print_exc()
                    except Exception as e:
                        log_message(f"生成测试数据失败：{str(e)}")
                        logger.error(f"生成测试数据失败：{e}")
                        import traceback
                        traceback.print_exc()
                    
                    # 保存历史记录
                    try:
                        history_entry = {
                            'id': f"{city}_{model_type}_{int(time.time())}",
                            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                            'model': model_type,
                            'city': city,
                            'epochs': epochs,
                            'seq_len': config.get('seq_len', 96),  # 序列长度
                            'pred_len': config.get('pred_len', 7),  # 预测步长
                            'task_type': task_type,  # 任务类型（短期/长期）
                            'train_loss': 0,  # 可以从训练日志中获取
                            'val_loss': 0,
                            'val_mae': 0,
                            'status': 'completed' if test_success else 'partial',
                            'user': 'admin',  # 当前用户
                            # 评估指标（转换为 float 避免 numpy 类型问题）
                            'mae': float(round(mae, 4)) if 'mae' in locals() else 0.0,
                            'rmse': float(round(rmse, 4)) if 'rmse' in locals() else 0.0,
                            'mape': float(round(mape, 4)) if 'mape' in locals() else 0.0,
                            'r2': float(round(r2, 4)) if 'r2' in locals() else 0.0
                        }
                        
                        # 直接保存历史记录到本地文件（训练线程中无法访问 request 对象）
                        history_file = os.path.join(PROJECT_ROOT, 'evaluation', 'history.json')
                        os.makedirs(os.path.dirname(history_file), exist_ok=True)
                        
                        if os.path.exists(history_file):
                            with open(history_file, 'r', encoding='utf-8') as f:
                                history_data = json.load(f)
                        else:
                            history_data = []
                        
                        history_data.append(history_entry)
                        history_data = history_data[-50:]
                        
                        with open(history_file, 'w', encoding='utf-8') as f:
                            json.dump(history_data, f, ensure_ascii=False, indent=2)
                        
                        logger.info(f"历史记录已保存到本地文件：{history_file}")
                        log_message("历史记录已保存")
                    except Exception as e:
                        log_message(f"保存历史记录失败：{str(e)}")
                        logger.error(f"保存历史记录失败：{e}")
                
                training_status['is_training'] = False
                training_status['progress'] = 100
                
            except Exception as e:
                training_status['is_training'] = False
                log_message(f"训练失败：{str(e)}")
                logger.error(f"训练失败：{e}")
                import traceback
                traceback.print_exc()
        
        # 启动训练线程
        thread = threading.Thread(target=train_thread)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'message': f'开始训练 {model_type} 模型'
        })
    except Exception as e:
        training_status['is_training'] = False
        logger.error(f"启动训练失败：{e}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/training_status')
@login_required
def get_training_status():
    """获取训练状态"""
    try:
        logs = []
        while not training_status['logs'].empty():
            logs.append(training_status['logs'].get())
        
        logger.debug(f"训练进度查询：返回 {len(logs)} 条日志")
        
        return jsonify({
            'is_training': training_status['is_training'],
            'current_model': training_status['current_model'],
            'current_city': training_status['current_city'],
            'progress': training_status['progress'],
            'logs': logs
        })
    except Exception as e:
        logger.error(f"获取训练状态失败：{e}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/stop_training')
@login_required
def stop_training():
    """停止训练"""
    try:
        logger.info("用户请求停止训练")
        # 这里可以添加停止训练的逻辑
        training_status['is_training'] = False
        logger.info("训练停止标志已设置")
        return jsonify({
            'success': True,
            'message': '训练已停止'
        })
    except Exception as e:
        logger.error(f"停止训练失败：{e}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/get_evaluation_results')
@login_required
def get_evaluation_results():
    """获取评估结果"""
    try:
        report_path = os.path.join(PROJECT_ROOT, 'evaluation', 'evaluation_report.csv')
        logger.info(f"查询评估结果，文件路径：{report_path}")
        
        if not os.path.exists(report_path):
            logger.warning(f"评估报告不存在：{report_path}")
            return jsonify({
                'success': False,
                'message': '评估报告不存在，请先进行评估'
            })
        
        import pandas as pd
        df = pd.read_csv(report_path)
        
        # 获取预测步长参数
        pred_len = request.args.get('pred_len', 'all')
        logger.info(f"过滤预测步长：{pred_len}")
        
        # 根据预测步长过滤结果
        if pred_len != 'all' and 'pred_len' in df.columns:
            try:
                pred_len_int = int(pred_len)
                df = df[df['pred_len'] == pred_len_int]
                logger.info(f"过滤后剩余 {len(df)} 条记录")
            except ValueError:
                logger.warning(f"无效的预测步长参数：{pred_len}")
        
        results = df.to_dict('records')
        
        logger.info(f"成功加载 {len(results)} 条评估记录")
        return jsonify({
            'success': True,
            'data': results
        })
    except Exception as e:
        logger.error(f"获取评估结果失败：{e}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/get_prediction_data', methods=['POST'])
@login_required
def get_prediction_data():
    """获取预测图表数据"""
    try:
        data = request.get_json()
        city = data.get('city', 'guangdong')
        model_type = data.get('model', 'amd')
        task_type = data.get('task_type', 'short')  # 新增任务类型参数
        
        logger.info(f"获取预测图表数据：city={city}, model={model_type}, task_type={task_type}")
        
        # 验证城市和模型
        if city not in ['guangdong', 'hubei']:
            logger.warning(f"不支持的城市：{city}")
            return jsonify({
                'success': False,
                'message': f'不支持的城市：{city}'
            })
        
        if model_type not in ['amd']:
            logger.warning(f"不支持的模型：{model_type}")
            return jsonify({
                'success': False,
                'message': f'不支持的模型：{model_type}'
            })
        
        # 直接加载处理后的数据并生成测试数据
        import pandas as pd
        import numpy as np
        from sklearn.preprocessing import StandardScaler
        
        # 根据任务类型选择数据文件
        if task_type == 'short':
            data_file = os.path.join(PROJECT_ROOT, 'data', 'carbon_all_processed_short.csv')
            seq_len = 96  # 输入过去96天
            pred_len = 7   # 预测未来7天
        else:
            data_file = os.path.join(PROJECT_ROOT, 'data', 'carbon_all_processed_long.csv')
            seq_len = 20   # 输入过去20根周线
            pred_len = 12  # 预测未来12根周线
        
        if not os.path.exists(data_file):
            logger.warning(f"数据文件不存在：{data_file}")
            return jsonify({
                'success': False,
                'message': '数据文件不存在，请先处理数据'
            })
        
        # 查找模型文件和配置
        if task_type == 'short':
            checkpoint_patterns = [
                f'carbon_{city.lower()}_price_short_{seq_len}_{pred_len}',
                f'carbon_{city.lower()}_price_{seq_len}_{pred_len}',
                f'carbon_{city}_price_short_{seq_len}_{pred_len}',
                f'carbon_{city}_price_{seq_len}_{pred_len}'
            ]
        else:
            # 长期预测使用 long 后缀
            checkpoint_patterns = [
                f'carbon_{city.lower()}_price_long_{seq_len}_{pred_len}',
                f'carbon_{city.lower()}_price_{seq_len}_{pred_len}',
                f'carbon_{city}_price_long_{seq_len}_{pred_len}',
                f'carbon_{city}_price_{seq_len}_{pred_len}'
            ]
        
        checkpoint_dir = None
        for pattern in checkpoint_patterns:
            potential_dir = os.path.join(PROJECT_ROOT, 'checkpoints', pattern)
            if os.path.exists(potential_dir):
                checkpoint_dir = potential_dir
                break
        
        if not checkpoint_dir:
            # 尝试从临时目录查找
            for pattern in checkpoint_patterns:
                potential_dir = os.path.join(PROJECT_ROOT, 'temp_checkpoints', pattern)
                if os.path.exists(potential_dir):
                    checkpoint_dir = potential_dir
                    break
        
        if not checkpoint_dir:
            logger.warning(f"检查点目录不存在：{checkpoint_patterns}")
            return jsonify({
                'success': False,
                'message': '模型文件不存在，请先训练模型'
            })
        
        # 加载模型文件
        model_file = os.path.join(checkpoint_dir, 'best.pt')
        if not os.path.exists(model_file):
            logger.warning(f"模型文件不存在：{model_file}")
            return jsonify({
                'success': False,
                'message': '模型文件不存在，请先训练模型'
            })
        
        # 加载配置文件
        config_file = os.path.join(checkpoint_dir, 'config.json')
        train_config = None
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                train_config = json.load(f)
            logger.info(f"从检查点加载配置：{train_config}")
        
        # 更新序列长度和预测长度
        if train_config:
            seq_len = train_config.get('seq_len', seq_len)
            pred_len = train_config.get('pred_len', pred_len)
            logger.info(f"使用配置中的序列长度：{seq_len}，预测长度：{pred_len}")
        
        # 加载数据
        df = pd.read_csv(data_file)
        df = df.set_index('date').sort_index()
        
        # 获取目标列
        target = 'GDEA_收盘价' if city == 'guangdong' else 'HBEA_收盘价'
        if target not in df.columns:
            logger.warning(f"目标列不存在：{target}")
            return jsonify({
                'success': False,
                'message': f'目标列不存在：{target}'
            })
        
        # 获取目标索引和特征数量
        target_idx = df.columns.get_loc(target)
        n_feature = df.shape[1]
        
        logger.info(f"序列长度：{seq_len}，预测长度：{pred_len}")
        
        logger.info(f"数据形状：{df.shape}，目标列索引：{target_idx}，特征数量：{n_feature}")
        logger.info(f"序列长度：{seq_len}，预测长度：{pred_len}")
        
        # 数据分割（与训练时保持一致）
        n = len(df)
        train_end = int(n * 0.7)
        val_end = n - int(n * 0.15)  # 85% 位置
        
        # 训练集
        train_df = df[:train_end]
        
        # 验证集（与训练时保持一致）
        val_df = df[train_end - seq_len: val_end]  # 从 train_end - seq_len 开始
        
        # 标准化
        scaler = StandardScaler()
        scaler.fit(train_df.values)
        val_data = scaler.transform(val_df.values)
        
        X_test_list = []
        y_test_list = []
        
        for i in range(len(val_data) - seq_len - pred_len + 1):
            x = val_data[i: i + seq_len]
            y = val_data[i + seq_len: i + seq_len + pred_len, target_idx:target_idx+1]
            X_test_list.append(x)
            y_test_list.append(y)
        
        if not X_test_list:
            logger.warning("生成测试数据失败，样本数为0")
            return jsonify({
                'success': False,
                'message': '生成测试数据失败，样本数为0'
            })
        
        X_test = np.array(X_test_list, dtype=np.float32)
        y_test = np.array(y_test_list, dtype=np.float32)
        
        logger.info(f"生成测试数据：X_test={X_test.shape}, y_test={y_test.shape}")
        
        # 加载模型进行预测
        import torch
        from models.tsAMD import AMD
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 使用与训练时相同的配置创建模型
        if train_config:
            model = AMD(
                input_shape=(seq_len, X_test.shape[2]),
                pred_len=pred_len,
                n_block=train_config.get('n_block', 2),
                dropout=train_config.get('dropout', 0.1),
                patch=train_config.get('patch', 8),
                k=train_config.get('mix_layer_num', 3),  # mix_layer_num
                c=train_config.get('mix_layer_scale', 2),  # mix_layer_scale
                alpha=train_config.get('alpha', 0.1),
                target_slice=slice(0, None),  # 与训练时一致
                norm=train_config.get('norm', True),
                layernorm=train_config.get('layernorm', True)
            ).to(device)
        else:
            model = AMD(
                input_shape=(seq_len, X_test.shape[2]),
                pred_len=pred_len,
                n_block=2,
                dropout=0.1,
                patch=8,
                k=3,  # mix_layer_num，与默认配置一致
                c=2,  # mix_layer_scale
                alpha=0.1,
                target_slice=slice(0, None),  # 与训练时一致
                norm=True,
                layernorm=True
            ).to(device)
        
        model.load_state_dict(torch.load(model_file))
        model.eval()
        
        # 进行预测
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for i in range(len(X_test)):
                x = torch.FloatTensor(X_test[i:i+1]).to(device)
                output, moe_loss = model(x)
                output_np = output.cpu().numpy()[0]
                predictions.append(output_np[:, -1])
                actuals.append(y_test[i, :, 0])
        
        predictions = np.array(predictions)  # (n_samples, pred_len)
        actuals = np.array(actuals)  # (n_samples, pred_len)
        
        logger.info(f"预测结果形状：predictions={predictions.shape}, actuals={actuals.shape}")
        logger.info(f"预测值范围（归一化）：[{predictions.min():.4f}, {predictions.max():.4f}]")
        logger.info(f"实际值范围（归一化）：[{actuals.min():.4f}, {actuals.max():.4f}]")
        
        # 反归一化
        n_samples = predictions.shape[0]
        pred_len = predictions.shape[1]
        
        # 创建完整的特征矩阵用于反归一化
        predictions_full = np.zeros((n_samples * pred_len, n_feature), dtype=np.float32)
        actuals_full = np.zeros((n_samples * pred_len, n_feature), dtype=np.float32)
        
        # 将预测值和实际值放到正确的位置
        predictions_full[:, target_idx] = predictions.flatten()
        actuals_full[:, target_idx] = actuals.flatten()
        
        # 反归一化
        predictions_inv = scaler.inverse_transform(predictions_full)[:, target_idx].reshape(n_samples, pred_len)
        actuals_inv = scaler.inverse_transform(actuals_full)[:, target_idx].reshape(n_samples, pred_len)
        
        logger.info(f"反归一化后预测值范围：[{predictions_inv.min():.2f}, {predictions_inv.max():.2f}]")
        logger.info(f"反归一化后实际值范围：[{actuals_inv.min():.2f}, {actuals_inv.max():.2f}]")
        
        # 计算评估指标
        mae = np.mean(np.abs(predictions_inv - actuals_inv))
        rmse = np.sqrt(np.mean((predictions_inv - actuals_inv) ** 2))
        
        # MAPE 只对正值计算
        mask = actuals_inv > 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((actuals_inv[mask] - predictions_inv[mask]) / actuals_inv[mask])) * 100
        else:
            mape = 0
        
        # R²
        ss_res = np.sum((actuals_inv - predictions_inv) ** 2)
        ss_tot = np.sum((actuals_inv - np.mean(actuals_inv)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        logger.info(f"评估指标 - MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.2f}%, R²: {r2:.4f}")
        
        # 计算每个时间步的平均值用于可视化
        pred_mean = np.mean(predictions_inv, axis=0)  # (pred_len,)
        actual_mean = np.mean(actuals_inv, axis=0)  # (pred_len,)
        
        # 准备返回数据 - 显示所有样本的平均值
        prediction_data = {
            'dates': [f'Day {i+1}' for i in range(pred_len)],
            'predictions': pred_mean.tolist(),
            'actuals': actual_mean.tolist(),
            'sampleCount': n_samples,
            'metrics': {
                'mae': float(mae),
                'rmse': float(rmse),
                'mape': float(mape),
                'r2': float(r2)
            }
        }
        
        return jsonify({
            'success': True,
            'data': prediction_data
        })
    except Exception as e:
        logger.error(f"获取预测数据失败：{e}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/get_history')
@login_required
def get_history():
    """获取历史记录"""
    try:
        history_file = os.path.join(PROJECT_ROOT, 'evaluation', 'history.json')
        
        if not os.path.exists(history_file):
            return jsonify({
                'success': True,
                'data': []
            })
        
        with open(history_file, 'r', encoding='utf-8') as f:
            history_data = json.load(f)
        
        return jsonify({
            'success': True,
            'data': history_data
        })
    except Exception as e:
        logger.error(f"获取历史记录失败：{e}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)