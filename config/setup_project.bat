@echo off
echo Настройка проекта прогнозирования финансовых инструментов
echo ==========================================================

echo Создание виртуальной среды...
python -m venv venv
if errorlevel 1 (
    echo ОШИБКА: Не удалось создать виртуальную среду!
    pause
    exit /b 1
)

echo Активация виртуальной среды...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ОШИБКА: Не удалось активировать виртуальную среду!
    pause
    exit /b 1
)

echo Обновление pip...
python -m pip install --upgrade pip

echo Установка PyTorch...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

echo Установка остальных зависимостей...
pip install pandas scikit-learn transformers sentence-transformers yfinance requests matplotlib seaborn plotly

echo.
echo ==========================================================
echo Настройка завершена успешно!
echo.
echo Для активации виртуальной среды используйте: activate_env.bat
echo Для запуска системы прогнозирования: python run_forecast.py
echo.
pause
