@echo off
chcp 65001 >nul
echo ============================================
echo    图像白平衡修复工具 - 可视化交互版
echo ============================================
echo.

echo 检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到Python，请先安装Python 3.7或更高版本
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo 检查依赖...
python -c "import cv2, numpy, PIL" >nul 2>&1
if errorlevel 1 (
    echo [提示] 正在安装必要的依赖包...
    python -m pip install --upgrade pip
    python -m pip install opencv-python numpy pillow
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络连接或手动安装:
        echo pip install opencv-python numpy pillow
        pause
        exit /b 1
    )
)

echo 启动应用程序...
echo.
python white_balance_gui.py

if errorlevel 1 (
    echo.
    echo [错误] 程序运行出错，请检查错误信息
    pause
)
