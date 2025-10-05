@echo off
echo Активация виртуальной среды для проекта прогнозирования финансовых инструментов
echo ================================================================================

if exist "venv\Scripts\activate.bat" (
    echo Активация виртуальной среды...
    call venv\Scripts\activate.bat
    echo.
    echo Виртуальная среда активирована!
    echo Для запуска системы прогнозирования выполните: python run_forecast.py
    echo Для деактивации выполните: deactivate
    echo.
    cmd /k
) else (
    echo ОШИБКА: Виртуальная среда не найдена!
    echo Сначала выполните: python -m venv venv
    echo Затем запустите этот скрипт снова.
    pause
)
