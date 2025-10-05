#!/usr/bin/env python3
"""
Переобучение моделей с поддержкой матрицы прогнозов 19×21
"""

import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
from typing import List, Dict

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.data_loader import DataLoader
from core.main_with_timesfm_tft import MVPFinancialForecaster

def retrain_models_for_matrix():
    """Переобучение всех моделей с поддержкой матрицы прогнозов"""
    print("🔄 Переобучение моделей с поддержкой матрицы прогнозов 19×21")
    print("="*70)
    
    # Загружаем данные
    loader = DataLoader()
    try:
        candles_df, news_df = loader.load_new_data()
        train_candles, test_candles, train_news, test_news = loader.split_data_by_date(
            candles_df, news_df, "2024-09-08"
        )
        print(f"✅ Данные загружены и разделены")
        print(f"   Обучающие: свечи {len(train_candles)}, новости {len(train_news)}")
        print(f"   Тестовые: свечи {len(test_candles)}, новости {len(test_news)}")
    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        return False
    
    # Получаем список тикеров
    if 'Symbol' in train_candles.columns:
        tickers = sorted(train_candles['Symbol'].unique())
    else:
        tickers = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
    
    print(f"📊 Найдено {len(tickers)} тикеров: {tickers}")
    
    # Переобучаем каждый тикер
    results = []
    start_time = time.time()
    
    for i, symbol in enumerate(tickers, 1):
        print(f"\n[{i}/{len(tickers)}] Переобучение модели для {symbol}")
        print("-" * 50)
        
        try:
            # Фильтруем данные по символу
            symbol_candles = train_candles[train_candles['Symbol'] == symbol] if 'Symbol' in train_candles.columns else train_candles
            symbol_news = train_news[train_news['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in train_news.columns else train_news
            
            if len(symbol_candles) == 0:
                print(f"⚠️ Нет данных для {symbol}, пропускаем")
                continue
            
            # Создаем прогнозист с новой архитектурой
            forecaster = MVPFinancialForecaster(symbol=symbol)
            
            # Обучение
            symbol_start = time.time()
            result = forecaster.train_mode(symbol_candles, symbol_news)
            symbol_time = time.time() - symbol_start
            
            results.append({
                'symbol': symbol,
                'status': 'success',
                'training_time': symbol_time,
                'data_points': len(symbol_candles)
            })
            
            print(f"✅ {symbol}: переобучен за {symbol_time:.1f} сек")
            
        except Exception as e:
            print(f"❌ Ошибка переобучения {symbol}: {e}")
            results.append({
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'training_time': 0,
                'data_points': 0
            })
    
    total_time = time.time() - start_time
    print(f"\n⏱️ Общее время переобучения: {total_time:.1f} сек ({total_time/60:.1f} мин)")
    
    # Статистика
    successful = [r for r in results if r['status'] == 'success']
    failed = [r for r in results if r['status'] == 'error']
    
    print(f"\n📊 ИТОГИ ПЕРЕОБУЧЕНИЯ:")
    print(f"✅ Успешно: {len(successful)} моделей")
    print(f"❌ Ошибок: {len(failed)} моделей")
    
    if successful:
        print(f"📈 Успешно переобученные модели:")
        for r in successful:
            print(f"   {r['symbol']}: {r['data_points']} точек, {r['training_time']:.1f} сек")
    
    if failed:
        print(f"❌ Модели с ошибками:")
        for r in failed:
            print(f"   {r['symbol']}: {r['error']}")
    
    return len(successful) > 0

def test_matrix_generation_after_retrain():
    """Тестирование генерации матрицы после переобучения"""
    print("\n🧪 Тестирование генерации матрицы после переобучения")
    print("="*60)
    
    # Загружаем данные
    loader = DataLoader()
    market_data, news_data = loader.load_new_data()
    
    # Получаем доступные тикеры
    if 'Symbol' in market_data.columns:
        available_tickers = sorted(market_data['Symbol'].unique())
    else:
        available_tickers = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
    
    # Выбираем первые 5 тикеров для теста
    test_tickers = available_tickers[:5]
    print(f"🎯 Тестируем на тикерах: {test_tickers}")
    
    # Генерируем матрицу
    forecaster = MVPFinancialForecaster()
    
    start_time = time.time()
    matrix_df = forecaster.predict_matrix_for_tickers(
        test_tickers, 
        market_data, 
        news_data
    )
    generation_time = time.time() - start_time
    
    if matrix_df.empty:
        print("❌ Не удалось сгенерировать матрицу")
        return False
    
    print(f"✅ Матрица сгенерирована за {generation_time:.2f} сек")
    print(f"📊 Размер матрицы: {matrix_df.shape[0]} тикеров × {matrix_df.shape[1]-1} дней")
    
    # Показываем результаты
    print("\n📈 Результаты матрицы прогнозов:")
    print(matrix_df.to_string(index=False))
    
    # Проверяем, что есть ненулевые значения
    non_zero_count = (matrix_df.iloc[:, 1:] != 0).sum().sum()
    total_values = matrix_df.shape[0] * (matrix_df.shape[1] - 1)
    
    print(f"\n📊 Анализ результатов:")
    print(f"   Ненулевых значений: {non_zero_count} из {total_values} ({non_zero_count/total_values*100:.1f}%)")
    
    if non_zero_count > 0:
        print(f"   Средняя доходность t+1: {matrix_df['t+1'].mean():.6f}")
        print(f"   Средняя доходность t+20: {matrix_df['t+20'].mean():.6f}")
        print(f"   Диапазон: {matrix_df.iloc[:, 1:].min().min():.6f} до {matrix_df.iloc[:, 1:].max().max():.6f}")
        
        # Сохраняем результаты
        output_path = forecaster.save_matrix_predictions(
            matrix_df, 
            "retrained_matrix_predictions.csv"
        )
        print(f"💾 Матрица сохранена: {output_path}")
        
        return True
    else:
        print("⚠️ Все значения в матрице равны нулю - возможно, есть проблемы с обучением")
        return False

def main():
    parser = argparse.ArgumentParser(description='Переобучение моделей с поддержкой матрицы')
    parser.add_argument('--mode', choices=['retrain', 'test', 'full'], default='full',
                       help='Режим работы: retrain (переобучение), test (тестирование), full (полный цикл)')
    
    args = parser.parse_args()
    
    if args.mode in ['retrain', 'full']:
        success = retrain_models_for_matrix()
        if not success:
            print("❌ Переобучение не удалось")
            return
    
    if args.mode in ['test', 'full']:
        success = test_matrix_generation_after_retrain()
        if success:
            print("\n✅ Тестирование прошло успешно!")
        else:
            print("\n❌ Тестирование не прошло")

if __name__ == "__main__":
    main()
