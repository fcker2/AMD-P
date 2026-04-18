#!/usr/bin/env python3
"""
测试训练 API 端点
"""
import json
import requests

# 测试数据
payload = {
    "model_type": "amd",
    "city": "guangdong",
    "epochs": 10
}

# 发送测试请求
try:
    print("测试 /api/train_model 端点...")
    response = requests.post(
        "http://localhost:5000/api/train_model",
        json=payload,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"响应状态码: {response.status_code}")
    print(f"响应内容: {response.text}")
    
    if response.status_code == 200:
        try:
            data = response.json()
            print(f"JSON 响应: {data}")
        except json.JSONDecodeError as e:
            print(f"JSON 解析错误: {e}")
    else:
        print(f"请求失败: {response.status_code}")
        
except Exception as e:
    print(f"请求出错: {e}")

print("测试完成")