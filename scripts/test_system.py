# coding=utf-8
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 添加项目根目录到路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # 项目根目录
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from carbon_prediction_system import CarbonPredictionSystem

def evaluate_performance(predictions, actuals):
    """评估预测性能"""
    # 展平数据
    predictions_flat = predictions.flatten()
    actuals_flat = actuals.flatten()
    
    # 计算评估指标
    mae = mean_absolute_error(actuals_flat, predictions_flat)
    mse = mean_squared_error(actuals_flat, predictions_flat)
    rmse = np.sqrt(mse)
    r2 = r2_score(actuals_flat, predictions_flat)
    
    # 计算平均绝对百分比误差 (MAPE)
    mape = np.mean(np.abs((actuals_flat - predictions_flat) / actuals_flat)) * 100
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape
    }

def test_all_cities():
    """测试所有城市的碳价格预测性能"""
    cities = {
        'shanghai': 'shanghai_price',
        'guangdong': 'guangdong_price',
        'chongqing': 'chongqing_price',
        'hubei': 'hubei_price'
    }
    
    results = {}
    
    for city_name, target in cities.items():
        print(f"\n测试 {city_name} 碳价格预测...")
        
        # 创建系统实例
        config = {
            'target': target,
            'seq_len': 30,
            'pred_len': 7,
            'batch_size': 64,
            'train_epochs': 50,
            'learning_rate': 0.0001
        }
        
        system = CarbonPredictionSystem(config)
        
        # 运行训练和预测
        model_path = system.train_model()
        predictions, actuals = system.predict(model_path)
        
        # 评估性能
        performance = evaluate_performance(predictions, actuals)
        results[city_name] = performance
        
        # 可视化结果
        save_path = os.path.join(model_path, f'{city_name}_predictions.png')
        system.visualize_results(predictions, actuals, save_path)
        
        # 打印性能指标
        print(f"{city_name} 性能指标:")
        for metric, value in performance.items():
            print(f"{metric}: {value:.4f}")
    
    # 生成性能报告
    generate_performance_report(results)
    
    return results

def generate_performance_report(results):
    """生成性能报告"""
    # 创建结果DataFrame
    df = pd.DataFrame(results).T
    
    # 保存到CSV
    report_path = os.path.join(ROOT, 'performance_report.csv')
    df.to_csv(report_path)
    print(f"\n性能报告已保存到: {report_path}")
    
    # 绘制性能对比图
    plot_performance_comparison(df)

def plot_performance_comparison(df):
    """绘制性能对比图"""
    metrics = ['MAE', 'RMSE', 'MAPE', 'R2']
    
    for metric in metrics:
        plt.figure(figsize=(10, 6))
        df[metric].plot(kind='bar', color='skyblue')
        plt.title(f'不同城市碳价格预测{metric}对比')
        plt.xlabel('城市')
        plt.ylabel(metric)
        plt.xticks(rotation=0)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # 保存图表
        save_path = os.path.join(ROOT, f'performance_{metric}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"{metric}对比图已保存到: {save_path}")
        plt.close()

def test_with_different_seq_len():
    """测试不同序列长度对预测性能的影响"""
    seq_lens = [15, 30, 45, 60]
    results = {}
    
    for seq_len in seq_lens:
        print(f"\n测试序列长度: {seq_len}")
        
        # 创建系统实例
        config = {
            'target': 'shanghai_price',
            'seq_len': seq_len,
            'pred_len': 7,
            'batch_size': 64,
            'train_epochs': 50,
            'learning_rate': 0.0001
        }
        
        system = CarbonPredictionSystem(config)
        
        # 运行训练和预测
        model_path = system.train_model()
        predictions, actuals = system.predict(model_path)
        
        # 评估性能
        performance = evaluate_performance(predictions, actuals)
        results[seq_len] = performance
        
        # 打印性能指标
        print(f"序列长度 {seq_len} 性能指标:")
        for metric, value in performance.items():
            print(f"{metric}: {value:.4f}")
    
    # 生成报告
    df = pd.DataFrame(results).T
    report_path = os.path.join(ROOT, 'seq_len_performance.csv')
    df.to_csv(report_path)
    print(f"\n序列长度性能报告已保存到: {report_path}")
    
    # 绘制对比图
    plt.figure(figsize=(12, 8))
    for metric in ['MAE', 'RMSE', 'MAPE', 'R2']:
        plt.plot(df.index, df[metric], marker='o', label=metric)
    plt.title('不同序列长度对预测性能的影响')
    plt.xlabel('序列长度')
    plt.ylabel('指标值')
    plt.legend()
    plt.grid()
    
    save_path = os.path.join(ROOT, 'seq_len_performance.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"序列长度性能对比图已保存到: {save_path}")
    plt.close()

def test_with_different_pred_len():
    """测试不同预测长度对预测性能的影响"""
    pred_lens = [3, 5, 7, 10, 14]
    results = {}
    
    for pred_len in pred_lens:
        print(f"\n测试预测长度: {pred_len}")
        
        # 创建系统实例
        config = {
            'target': 'shanghai_price',
            'seq_len': 30,
            'pred_len': pred_len,
            'batch_size': 64,
            'train_epochs': 50,
            'learning_rate': 0.0001
        }
        
        system = CarbonPredictionSystem(config)
        
        # 运行训练和预测
        model_path = system.train_model()
        predictions, actuals = system.predict(model_path)
        
        # 评估性能
        performance = evaluate_performance(predictions, actuals)
        results[pred_len] = performance
        
        # 打印性能指标
        print(f"预测长度 {pred_len} 性能指标:")
        for metric, value in performance.items():
            print(f"{metric}: {value:.4f}")
    
    # 生成报告
    df = pd.DataFrame(results).T
    report_path = os.path.join(ROOT, 'pred_len_performance.csv')
    df.to_csv(report_path)
    print(f"\n预测长度性能报告已保存到: {report_path}")
    
    # 绘制对比图
    plt.figure(figsize=(12, 8))
    for metric in ['MAE', 'RMSE', 'MAPE', 'R2']:
        plt.plot(df.index, df[metric], marker='o', label=metric)
    plt.title('不同预测长度对预测性能的影响')
    plt.xlabel('预测长度')
    plt.ylabel('指标值')
    plt.legend()
    plt.grid()
    
    save_path = os.path.join(ROOT, 'pred_len_performance.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"预测长度性能对比图已保存到: {save_path}")
    plt.close()

def main():
    """主测试函数"""
    print("开始测试碳交易价格预测系统...")
    
    # 测试所有城市
    print("\n=== 测试所有城市的碳价格预测 ===")
    test_all_cities()
    
    # 测试不同序列长度
    print("\n=== 测试不同序列长度对预测性能的影响 ===")
    test_with_different_seq_len()
    
    # 测试不同预测长度
    print("\n=== 测试不同预测长度对预测性能的影响 ===")
    test_with_different_pred_len()
    
    print("\n系统测试完成!")

if __name__ == '__main__':
    main()
