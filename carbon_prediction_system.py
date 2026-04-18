# coding=utf-8
import os
import sys
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch

# 添加项目根目录到路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # 项目根目录
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from scripts.carbon_data_crawler import CarbonDataCrawler
from utils.dataloader import CustomDataLoader
from models.tsAMD import AMD
from utils.general import set_seed

class CarbonPredictionSystem:
    def __init__(self, config=None):
        self.config = config or self._get_default_config()
        self.data_dir = os.path.join(ROOT, 'data')
        self.checkpoint_dir = os.path.join(ROOT, 'checkpoints')
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
    
    def _get_default_config(self):
        """获取默认配置"""
        return {
            'data_file': os.path.join(self.data_dir, 'carbon_all.csv'),
            'target': 'GDEA_收盘价',
            'feature_type': 'M',
            'seq_len': 30,
            'pred_len': 7,
            'batch_size': 64,
            'train_epochs': 50,
            'learning_rate': 0.0001,
            'n_block': 2,
            'patch': 8,
            'mix_layer_num': 3,
            'mix_layer_scale': 2,
            'alpha': 0.5,
            'dropout': 0.1,
            'norm': True,
            'layernorm': True,
            'seed': 2024
        }
    
    def crawl_data(self):
        """爬取碳交易数据"""
        print("开始爬取碳交易数据...")
        crawler = CarbonDataCrawler()
        result = crawler.crawl_all()
        if result is not None:
            print("数据爬取成功!")
            return True
        else:
            print("数据爬取失败!")
            return False
    
    def preprocess_data(self):
        """预处理数据"""
        print("开始预处理数据...")
        if not os.path.exists(self.config['data_file']):
            print(f"数据文件不存在：{self.config['data_file']}")
            return False
        
        # 读取数据
        df = pd.read_csv(self.config['data_file'])
        
        # 处理缺失值 - 使用前向填充
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # 确保日期格式正确
        df['date'] = pd.to_datetime(df['date'])
        
        # 按日期排序
        df = df.sort_values('date')
        
        # 保存预处理后的数据
        processed_file = os.path.join(self.data_dir, 'carbon_all_processed.csv')
        df.to_csv(processed_file, index=False, encoding='utf-8')
        print(f"数据预处理完成，保存到：{processed_file}")
        
        # 更新数据文件路径
        self.config['data_file'] = processed_file
        return True
    
    def train_model(self):
        """训练模型"""
        print("开始训练模型...")
        
        # 设置随机种子
        set_seed(self.config['seed'])
        
        # 选择设备
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"使用设备：{device}")
        
        # 加载数据
        data_loader = CustomDataLoader(
            self.config['data_file'],
            self.config['batch_size'],
            self.config['seq_len'],
            self.config['pred_len'],
            self.config['feature_type'],
            self.config['target'],
        )
        
        train_data = data_loader.get_train()
        val_data = data_loader.get_val()
        test_data = data_loader.get_test()
        
        # 创建模型
        model = AMD(
            input_shape=(self.config['seq_len'], data_loader.n_feature),
            pred_len=self.config['pred_len'],
            n_block=self.config['n_block'],
            dropout=self.config['dropout'],
            patch=self.config['patch'],
            k=self.config['mix_layer_num'],
            c=self.config['mix_layer_scale'],
            alpha=self.config['alpha'],
            target_slice=data_loader.target_slice,
            norm=self.config['norm'],
            layernorm=self.config['layernorm']
        ).to(device)
        
        print(f"模型参数数量：{sum(p.numel() for p in model.parameters())}")
        
        # 设置优化器和损失函数
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config['learning_rate'], weight_decay=1e-9)
        
        # 创建保存目录（使用英文路径避免 PyTorch Windows 中文路径问题）
        target_name = self.config['target'].replace('收盘价', 'price').replace('GDEA', 'Guangdong').replace('HBEA', 'Hubei')
        model_name = f"carbon_{target_name}_{self.config['seq_len']}_{self.config['pred_len']}"
        
        # 使用纯英文临时路径保存（避免 Windows 中文路径问题）
        import shutil
        
        # 在项目根目录创建临时英文文件夹
        temp_root = os.path.join(ROOT, 'temp_checkpoints')
        os.makedirs(temp_root, exist_ok=True)
        save_directory = os.path.join(temp_root, model_name)
        os.makedirs(save_directory, exist_ok=True)
        
        print(f"模型将保存到临时目录：{save_directory}")
        final_save_directory = os.path.join(self.checkpoint_dir, model_name)
        
        # 训练模型
        best_loss = float('inf')
        best_model = None
        training_failed = False
        
        for epoch in range(self.config['train_epochs']):
            # 训练
            model.train()
            train_loss = 0
            for batch_x, batch_y in train_data:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs, moe_loss = model(batch_x)
                
                # 检查 NaN
                if torch.isnan(outputs).any() or torch.isnan(batch_y).any():
                    print(f"⚠️ 警告：Epoch {epoch+1} 检测到 NaN 值！")
                    training_failed = True
                    break
                
                loss = criterion(outputs, batch_y) + moe_loss
                
                # 检查 loss 是否为 NaN
                if torch.isnan(loss):
                    print(f"⚠️ 警告：Epoch {epoch+1} 训练 loss 为 NaN！")
                    training_failed = True
                    break
                    
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            if training_failed:
                break
            
            # 验证
            model.eval()
            val_loss = 0
            val_mae = 0
            with torch.no_grad():
                for batch_x, batch_y in val_data:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    outputs, moe_loss = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    mae = torch.abs(outputs - batch_y).mean().item()
                    val_mae += mae
            
            train_loss /= len(train_data)
            val_loss /= len(val_data)
            val_mae /= len(val_data)
            
            print(f"Epoch {epoch+1}/{self.config['train_epochs']}: 训练损失={train_loss:.4f}, 验证损失={val_loss:.4f}, 验证 MAE={val_mae:.4f}")
            
            # 检查验证损失是否为 NaN
            if np.isnan(val_loss):
                print(f"⚠️ 警告：Epoch {epoch+1} 验证损失为 NaN！")
                training_failed = True
                break
            
            # 保存最佳模型（使用文件对象避免 Windows 路径问题）
            if val_loss < best_loss:
                best_loss = val_loss
                best_model = model.state_dict()
                model_path = os.path.join(save_directory, "best.pt")
                try:
                    # 使用二进制文件对象保存
                    with open(model_path, 'wb') as f:
                        torch.save(best_model, f)
                    print(f"保存最佳模型，损失：{best_loss:.4f}")
                except Exception as e:
                    print(f"保存模型失败：{e}")
                    # 尝试直接保存到项目根目录
                    fallback_path = os.path.join(ROOT, f"best_model_{target_name}.pt")
                    with open(fallback_path, 'wb') as f:
                        torch.save(best_model, f)
                    print(f"模型已保存到备用路径：{fallback_path}")
        
        # 训练结束检查
        if training_failed:
            print("❌ 训练失败：检测到 NaN 值，无法保存模型")
            print("建议：检查数据质量、学习率设置、或模型配置")
            return None
        
        if best_model is None:
            print("❌ 训练失败：未找到有效的模型权重")
            print("建议：检查学习率是否过高、数据是否已归一化")
            return None
        
        # 测试模型
        print("加载最佳模型进行测试...")
        model.load_state_dict(best_model)
        model.eval()
        test_loss = 0
        test_mae = 0
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_data:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs, moe_loss = model(batch_x)
                loss = criterion(outputs, batch_y)
                test_loss += loss.item()
                mae = torch.abs(outputs - batch_y).mean().item()
                test_mae += mae
                predictions.append(outputs.cpu().numpy())
                actuals.append(batch_y.cpu().numpy())
        
        test_loss /= len(test_data)
        test_mae /= len(test_data)
        print(f"测试损失：{test_loss:.4f}, 测试MAE: {test_mae:.4f}")
        
        # 保存测试结果
        predictions = np.concatenate(predictions, axis=0)
        actuals = np.concatenate(actuals, axis=0)
        
        # 反归一化（处理 3D 数组）
        if data_loader.scaler:
            if data_loader.target_slice:
                # 对于 MS 模式
                # predictions shape: (n_samples, pred_len, 1)
                n_samples = predictions.shape[0]
                predictions_2d = predictions.reshape(-1, 1)
                predictions = data_loader.scaler.inverse_transform(
                    np.concatenate([np.zeros((predictions_2d.shape[0], data_loader.n_feature - 1)), predictions_2d], axis=1)
                )[:, -1:].reshape(n_samples, -1, 1)
                
                actuals_2d = actuals.reshape(-1, 1)
                actuals = data_loader.scaler.inverse_transform(
                    np.concatenate([np.zeros((actuals_2d.shape[0], data_loader.n_feature - 1)), actuals_2d], axis=1)
                )[:, -1:].reshape(n_samples, -1, 1)
            else:
                # 对于 M 模式
                predictions = data_loader.scaler.inverse_transform(predictions.reshape(-1, data_loader.n_feature)).reshape(predictions.shape)
                actuals = data_loader.scaler.inverse_transform(actuals.reshape(-1, data_loader.n_feature)).reshape(actuals.shape)
        
        # 保存预测结果
        result_df = pd.DataFrame({
            'actual': actuals.flatten(),
            'prediction': predictions.flatten()
        })
        result_file = os.path.join(save_directory, 'predictions.csv')
        result_df.to_csv(result_file, index=False)
        print(f"预测结果已保存到：{result_file}")
        
        # 保存配置
        config_file = os.path.join(save_directory, 'config.json')
        with open(config_file, 'w') as f:
            json.dump(self.config, f, indent=4)
        print(f"配置已保存到：{config_file}")
        
        # 训练完成，将结果复制到最终目录
        print(f"将训练结果复制到最终目录：{final_save_directory}")
        if os.path.exists(final_save_directory):
            shutil.rmtree(final_save_directory)
        shutil.copytree(save_directory, final_save_directory)
        print(f"复制完成")
        
        return final_save_directory
    
    def predict(self, model_path, input_data=None):
        """使用模型进行预测"""
        print("开始预测...")
        
        # 加载配置
        config_file = os.path.join(model_path, 'config.json')
        if not os.path.exists(config_file):
            print(f"配置文件不存在：{config_file}")
            return None
        
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        # 加载数据
        if input_data is None:
            data_loader = CustomDataLoader(
                config['data_file'],
                config['batch_size'],
                config['seq_len'],
                config['pred_len'],
                config['feature_type'],
                config['target'],
            )
            test_data = data_loader.get_test()
        else:
            # 使用提供的输入数据
            pass
        
        # 选择设备
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # 创建模型
        model = AMD(
            input_shape=(config['seq_len'], data_loader.n_feature),
            pred_len=config['pred_len'],
            dropout=config['dropout'],
            n_block=config['n_block'],
            patch=config['patch'],
            k=config['mix_layer_num'],
            c=config['mix_layer_scale'],
            alpha=config['alpha'],
            target_slice=data_loader.target_slice,
            norm=config['norm'],
            layernorm=config['layernorm']
        ).to(device)
        
        # 加载模型权重
        model_path_file = os.path.join(model_path, 'best.pt')
        if not os.path.exists(model_path_file):
            print(f"模型文件不存在：{model_path_file}")
            return None
        
        model.load_state_dict(torch.load(model_path_file))
        model.eval()
        
        # 进行预测
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_data:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs, _ = model(batch_x)
                predictions.append(outputs.cpu().numpy())
                actuals.append(batch_y.cpu().numpy())
        
        predictions = np.concatenate(predictions, axis=0)
        actuals = np.concatenate(actuals, axis=0)
        
        # 反归一化
        if data_loader.scaler:
            if data_loader.target_slice:
                # 对于 MS 模式
                predictions = data_loader.scaler.inverse_transform(
                    np.concatenate([np.zeros((predictions.shape[0], predictions.shape[1], data_loader.n_feature - 1)), predictions], axis=2)
                )[:, :, -1:]
                actuals = data_loader.scaler.inverse_transform(
                    np.concatenate([np.zeros((actuals.shape[0], actuals.shape[1], data_loader.n_feature - 1)), actuals], axis=2)
                )[:, :, -1:]
            else:
                # 对于 M 模式
                predictions = data_loader.scaler.inverse_transform(predictions.reshape(-1, data_loader.n_feature)).reshape(predictions.shape)
                actuals = data_loader.scaler.inverse_transform(actuals.reshape(-1, data_loader.n_feature)).reshape(actuals.shape)
        
        return predictions, actuals
    
    def visualize_results(self, predictions, actuals, save_path=None):
        """可视化预测结果"""
        print("开始可视化结果...")
        
        # 展平数据
        predictions_flat = predictions.flatten()
        actuals_flat = actuals.flatten()
        
        # 创建时间轴
        time_steps = range(len(predictions_flat))
        
        # 绘制图表
        plt.figure(figsize=(12, 6))
        plt.plot(time_steps, actuals_flat, label='实际值', color='blue')
        plt.plot(time_steps, predictions_flat, label='预测值', color='red', linestyle='--')
        plt.title('碳交易价格预测结果')
        plt.xlabel('时间步')
        plt.ylabel('价格')
        plt.legend()
        plt.grid(True)
        
        # 保存或显示
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"可视化结果已保存到：{save_path}")
        else:
            plt.show()
    
    def run(self, crawl=False, preprocess=False, train=False, predict=False, visualize=False):
        """运行完整流程"""
        if crawl:
            self.crawl_data()
        
        if preprocess:
            self.preprocess_data()
        
        model_path = None
        if train:
            model_path = self.train_model()
        
        predictions = None
        actuals = None
        if predict:
            if model_path is None:
                # 查找最新的模型
                model_dirs = [d for d in os.listdir(self.checkpoint_dir) if d.startswith('carbon_')]
                if model_dirs:
                    model_dirs.sort(key=lambda x: os.path.getmtime(os.path.join(self.checkpoint_dir, x)), reverse=True)
                    model_path = os.path.join(self.checkpoint_dir, model_dirs[0])
                else:
                    print("没有找到模型目录")
                    return
            
            predictions, actuals = self.predict(model_path)
        
        if visualize and predictions is not None and actuals is not None:
            if model_path:
                save_path = os.path.join(model_path, 'predictions.png')
                self.visualize_results(predictions, actuals, save_path)
            else:
                self.visualize_results(predictions, actuals)

def parse_args():
    parser = argparse.ArgumentParser(description='碳交易价格预测系统')
    parser.add_argument('--crawl', action='store_true', help='爬取碳交易数据')
    parser.add_argument('--preprocess', action='store_true', help='预处理数据')
    parser.add_argument('--train', action='store_true', help='训练模型')
    parser.add_argument('--predict', action='store_true', help='使用模型进行预测')
    parser.add_argument('--visualize', action='store_true', help='可视化预测结果')
    parser.add_argument('--target', type=str, default='shanghai_price', help='目标变量')
    parser.add_argument('--seq_len', type=int, default=30, help='输入序列长度')
    parser.add_argument('--pred_len', type=int, default=7, help='预测序列长度')
    parser.add_argument('--batch_size', type=int, default=64, help='批量大小')
    parser.add_argument('--train_epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='学习率')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    # 创建配置
    config = {
        'target': args.target,
        'seq_len': args.seq_len,
        'pred_len': args.pred_len,
        'batch_size': args.batch_size,
        'train_epochs': args.train_epochs,
        'learning_rate': args.learning_rate
    }
    
    # 创建系统实例
    system = CarbonPredictionSystem(config)
    
    # 运行流程
    system.run(
        crawl=args.crawl,
        preprocess=args.preprocess,
        train=args.train,
        predict=args.predict,
        visualize=args.visualize
    )
