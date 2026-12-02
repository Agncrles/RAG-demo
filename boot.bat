@echo off
rem 双击后检查 Python、安装依赖并打开网页。
setlocal EnableExtensions
cd /d "%~dp0"
title 知识库助手

if not exist ".env" (
    echo 还没有 .env。
    echo 请把 .env.example 复制成 .env，并填上 SILICONFLOW_API_KEY。
    pause
    exit /b 1
)

netstat -ano | findstr ":8501" | findstr "LISTENING" >nul
if not errorlevel 1 (
    echo 页面已经在运行：http://localhost:8501
    start "" "http://localhost:8501"
    exit /b 0
)

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "E:\anaconda\envs\langgraph\python.exe" set "PY=E:\anaconda\envs\langgraph\python.exe"

if not defined PY goto :createvenv
goto :checkdeps

:createvenv
where py >nul 2>&1
if errorlevel 1 goto :nopython
py -3 -c "import sys; raise SystemExit(0 if sys.version_info>=(3,11) else 1)" >nul 2>&1
if errorlevel 1 goto :nopython
echo 第一次运行，正在创建虚拟环境并安装依赖，需要联网。
py -3 -m venv ".venv"
if errorlevel 1 goto :nopython
set "PY=%~dp0.venv\Scripts\python.exe"

:checkdeps
"%PY%" -c "import streamlit,chromadb,langchain_openai" >nul 2>&1
if not errorlevel 1 goto :run
echo 正在安装依赖，需要联网。
"%PY%" -m pip install -U pip
"%PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo 依赖安装失败。
    pause
    exit /b 1
)

:run
if not exist "G:\MinerU\.venv\Scripts\python.exe" (
    echo 未找到 G:\MinerU。已经入库的资料可以提问；新的 PDF 和 DOCX 需要 MinerU。
)
echo 正在打开 http://localhost:8501
start "" "http://localhost:8501"
"%PY%" -m streamlit run "%~dp0app_file_upload.py" --server.headless true --server.port 8501
if errorlevel 1 pause
exit /b 0

:nopython
echo 没有找到 Python 3.11 或更高版本。
echo 请先安装 Python，并勾选 Add python.exe to PATH。
echo https://www.python.org/downloads/
pause
exit /b 1
