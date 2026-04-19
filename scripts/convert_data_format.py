# coding=utf-8
"""
数据格式转换脚本
将原始碳交易数据转换为程序需要的格式
修复编码问题，确保中文字符正确处理
"""
import pandas as pd
import os
import sys

def read_csv_with_encoding(filepath):
    """
    尝试多种编码读取CSV文件
    """
    encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030']
    for encoding in encodings:
        try:
            df = pd.read_csv(filepath, encoding=encoding)
            print(f"成功使用 {encoding} 编码读取文件")
            return df
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"使用 {encoding} 读取时出错: {e}")
            continue

    raise ValueError(f"无法使用任何已知编码读取文件: {filepath}")

def convert_carbon_data():
    """
    将原始碳交易数据转换为程序需要的格式
    """
    print("=" * 60)
    print("碳交易数据格式转换")
    print("=" * 60)

    raw_data_file = 'data.bak/row/碳排放权交易数据_不含上海重庆_20260405_215832.csv'
    output_data_file = 'data/carbon_all.csv'

    print(f"\n1. 读取原始数据: {raw_data_file}")
    df_raw = read_csv_with_encoding(raw_data_file)

    print(f"\n原始数据形状: {df_raw.shape}")
    print(f"原始数据列: {df_raw.columns.tolist()}")
    print("\n原始数据前5行:")
    print(df_raw.head())

    print("\n2. 数据透视和转换...")

    df_raw['date'] = pd.to_datetime(df_raw['日期'])
    df_raw = df_raw.drop('日期', axis=1)

    df_pivot = df_raw.pivot_table(
        index='date',
        columns='品种',
        values=['收盘价', '成交量'],
        aggfunc='first'
    )

    df_pivot.columns = [f'{col[1]}_{col[0]}' for col in df_pivot.columns]
    df_pivot = df_pivot.reset_index()

    df_pivot = df_pivot.sort_values('date')

    print(f"\n转换后数据形状: {df_pivot.shape}")
    print(f"转换后数据列: {df_pivot.columns.tolist()}")
    print("\n转换后数据前5行:")
    print(df_pivot.head())

    print("\n3. 保存转换后的数据...")
    os.makedirs(os.path.dirname(output_data_file), exist_ok=True)

    df_pivot.to_csv(output_data_file, index=False, encoding='utf-8')
    print(f"转换后的数据已保存到: {output_data_file}")

    print("\n4. 验证保存的数据...")
    df_verify = pd.read_csv(output_data_file, encoding='utf-8')
    print(f"验证读取成功，列名: {df_verify.columns.tolist()}")
    print("\n验证数据前5行:")
    print(df_verify.head())

    print("\n" + "=" * 60)
    print("数据转换完成！")
    print("=" * 60)

    return df_pivot

if __name__ == '__main__':
    convert_carbon_data()