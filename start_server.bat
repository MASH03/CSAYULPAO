@echo off
title PneumoVision AI — Flask Server
color 0A
chcp 65001 >nul 2>&1

echo.
echo  ╔══════════════════════════════════════════════╗
echo  ║       PneumoVision AI — Chest X-Ray          ║
echo  ║       Pneumonia Detection System              ║
echo  ║       MobileNetV2 · PyTorch · Flask           ║
echo  ╚══════════════════════════════════════════════╝
echo.
echo  Model  : pneumonia_model_weights.pth (ResNet18)
echo  Classes: No Disease ^| Bacterial Pneumonia ^| Viral Pneumonia ^| Non-Xray Gray Image
echo  Port   : http://localhost:5050
echo  UI     : Open index.html in your browser
echo.
echo  [1/2] Installing Python dependencies...
echo  (First run may take a moment — packages will be cached)
echo.

uv run --python 3.11 ^
  --with flask ^
  --with flask-cors ^
  --with torch ^
  --with torchvision ^
  --with pillow ^
  --with numpy ^
  --with opencv-python ^
  python server.py

echo.
echo  ══════════════════════════════════════════════
echo  Server stopped. Press any key to exit.
pause >nul
