@echo off

REM 切换到 UTF-8 编码
chcp 65001 > nul

REM 启动 Web 应用
python web.bak\app.py