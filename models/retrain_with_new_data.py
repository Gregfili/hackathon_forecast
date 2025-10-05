#!/usr/bin/env python3
"""
Основной скрипт для продолжения обучения всех моделей на новых данных
Соблюдает ограничение: обучение только на данных до 8 сентября 2024
"""

import os
import sys
import time
import argparse
import pandas as pd
from datetime import datetime

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.data_loader import DataLoader
from core.main_with_timesfm_tft import MVPFinancialForecaster

def main():
    parser = argparse.ArgumentParser(description='Продолжение обучения моделей на новых данных')
    parser.add_argument('--mode', choices=['continue', 'test', 'full'], default='full',
                       help='Режим работы: continue (продолжение обучения), test (тестирование), full (полный цикл)')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Директория с данными')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                       help='Скорость обучения для продолжения')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Количество эпох для продолжения обучения')
    parser.add_argument('--symbols', type=str, nargs='+', default=None,
                       help='Список символов для обработки (по умолчанию все)')
    
    args = parser.parse_args()
    
    print("🚀 Запуск системы продолжения обучения на новых данных")
    print(f"📅 ВАЖНО: Обучение только на данных ДО 8 сентября 2024")
    print(f"📅 Тестирование только на данных ПОСЛЕ 8 сентября 2024")
    print(f"📁 Директория данных: {args.data_dir}")
    print(f"⚙️ Режим: {args.mode}")
    
    if args.mode in ['continue', 'full']:
        print(f"\n🔄 ЭТАП 1: Продолжение обучения моделей")
        print(f"⚙️ Параметры: lr={args.learning_rate}, epochs={args.epochs}")
        
        # Импортируем и запускаем продолжение обучения
        from continue_training import continue_training_all_models
        
        continue_training_all_models(
            data_dir=args.data_dir,
            learning_rate=args.learning_rate,
            epochs=args.epochs
        )
    
    if args.mode in ['test', 'full']:
        print(f"\n🧪 ЭТАП 2: Тестирование обновленных моделей")
        
        # Импортируем и запускаем тестирование
        from test_updated_models import test_updated_models
        
        test_updated_models(data_dir=args.data_dir)
    
    print(f"\n✅ Процесс завершен!")
    print(f"📄 Результаты сохранены в {args.data_dir}/predictions/")

if __name__ == "__main__":
    main()
