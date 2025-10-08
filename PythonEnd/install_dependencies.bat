@echo off
echo ========================================
echo   安装Python依赖包
echo ========================================
echo.

echo 正在安装依赖...
pip install gymnasium numpy pandas torch stable-baselines3 sb3-contrib py4j pyyaml

echo.
echo ========================================
echo 依赖安装完成！
echo ========================================
pause

