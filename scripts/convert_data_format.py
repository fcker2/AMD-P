# coding=utf-8
"""
数据格式转换脚本
将原始数据转换为程序需要的格式
"""
import pandas as pd
import os

# 读取原始数据
data_file = 'data/carbon_all.csv'
df = pd.read_csv(data_file)

print(f"原始数据形状：{df.shape}")
print(f"原始数据列：{df.columns.tolist()}")
print(df.head())

# 转换数据格式
# 将日期设为索引
df['date'] = pd.to_datetime(df['日期'])
df = df.drop('日期', axis=1)

# 数据透视：将品种列展开为多个列
df_pivot = df.pivot_table(
    index='date',
    columns='品种',
    values=['收盘价', '成交量'],
    aggfunc='first'
)

# 重命名列
df_pivot.columns = [f'{col[1]}_{col[0]}' for col in df_pivot.columns]

# 重置索引
df_pivot = df_pivot.reset_index()

print(f"\n转换后数据形状：{df_pivot.shape}")
print(f"转换后数据列：{df_pivot.columns.tolist()}")
print(df_pivot.head())

# 保存转换后的数据
output_file = 'data/carbon_all.csv'
df_pivot.to_csv(output_file, index=False, encoding='utf-8')
print(f"\n转换后的数据已保存到：{output_file}")

# 显示数据基本信息
print("\n数据基本信息：")
print(df_pivot.info())
print("\n数据描述统计：")
print(df_pivot.describe())
