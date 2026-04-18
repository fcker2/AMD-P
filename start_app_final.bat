@echo off

REM 切换到 UTF-8 编码
chcp 65001 > nul

REM 设置 Python 编码环境变量
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

REM 启动 Web 应用
python web.bak\app.py