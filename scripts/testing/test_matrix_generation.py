#!/usr/bin/env python3
"""
Тест генерации матрицы прогнозов 19×21
"""

import os
import sys
import time
import pandas as pd
import numpy as np

from core.data_loader import DataLoader
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from core.main_with_timesfm_tft import MVPFinancialForecaster

def test_matrix_generation():
    """Тест генерации матрицы прогнозов"""
    print("🧪 Тестирование генерации матрицы прогнозов 19×21")
    print("="*60)
    
    # Загружаем данные
    loader = DataLoader()
    try:
        market_data, news_data = loader.load_new_data()
        print(f"✅ Данные загружены: свечи {len(market_data)}, новости {len(news_data)}")
    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        return False
    
    # Получаем доступные тикеры
    if 'Symbol' in market_data.columns:
        available_tickers = sorted(market_data['Symbol'].unique())
    else:
        available_tickers = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
    
    print(f"📊 Доступно тикеров: {len(available_tickers)}")
    print(f"   Первые 10: {available_tickers[:10]}")
    
    # Выбираем тестовые тикеры (первые 5)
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
    
    # Статистика
    print(f"\n📊 Статистика:")
    print(f"   Средняя доходность t+1: {matrix_df['t+1'].mean():.6f}")
    print(f"   Средняя доходность t+20: {matrix_df['t+20'].mean():.6f}")
    print(f"   Диапазон доходностей: {matrix_df.iloc[:, 1:].min().min():.6f} до {matrix_df.iloc[:, 1:].max().max():.6f}")
    
    # Сохраняем результаты
    output_path = forecaster.save_matrix_predictions(
        matrix_df, 
        "test_matrix_predictions.csv"
    )
    print(f"💾 Матрица сохранена: {output_path}")
    
    return True

def test_single_ticker_prediction():
    """Тест прогнозирования для одного тикера"""
    print("\n🔍 Тестирование прогнозирования для одного тикера")
    print("-" * 40)
    
    # Загружаем данные
    loader = DataLoader()
    market_data, news_data = loader.load_new_data()
    
    # Выбираем первый доступный тикер
    if 'Symbol' in market_data.columns:
        test_ticker = market_data['Symbol'].iloc[0]
    else:
        test_ticker = "AAPL"
    
    print(f"🎯 Тестируем тикер: {test_ticker}")
    
    # Фильтруем данные
    symbol_candles = market_data[market_data['Symbol'] == test_ticker] if 'Symbol' in market_data.columns else market_data
    symbol_news = news_data[news_data['tickers'].fillna('').astype(str).str.contains(test_ticker, case=False, na=False)] if 'tickers' in news_data.columns else news_data
    
    print(f"📊 Данные для {test_ticker}: свечи {len(symbol_candles)}, новости {len(symbol_news)}")
    
    # Создаем прогнозист
    forecaster = MVPFinancialForecaster(symbol=test_ticker)
    
    # Проверяем артефакты
    artifact_path = f"artifacts/{test_ticker}_artifacts.pkl"
    if os.path.exists(artifact_path):
        print(f"✅ Найдены артефакты для {test_ticker}")
        forecaster.load_artifacts()
        
        # Получаем прогнозы
        predictions = forecaster.predict_mode(symbol_candles, symbol_news)
        
        print(f"📈 Прогнозы для {test_ticker}:")
        print(f"   r̂t+1: {predictions.get('r_t_plus_1', 'N/A')}")
        print(f"   R̂t+20: {predictions.get('R_t_plus_20', 'N/A')}")
        print(f"   P_t+1: {predictions.get('P_t_plus_1', 'N/A')}")
        print(f"   P_t+20: {predictions.get('P_t_plus_20', 'N/A')}")
        
        # Проверяем полный горизонт
        if 'full_horizon_returns' in predictions:
            full_returns = predictions['full_horizon_returns']
            print(f"   Полный горизонт (21 день): {len(full_returns)} значений")
            print(f"   Первые 5 дней: {full_returns[:5]}")
            print(f"   Последние 5 дней: {full_returns[-5:]}")
        else:
            print("   ⚠️ Полный горизонт не найден в прогнозах")
    
    else:
        print(f"⚠️ Артефакты для {test_ticker} не найдены")
        print("   Сначала выполните обучение: python main_with_timesfm_tft.py --mode train --symbol {test_ticker}")

if __name__ == "__main__":
    print("🚀 Запуск тестов генерации матрицы прогнозов")
    
    # Тест 1: Генерация матрицы
    success1 = test_matrix_generation()
    
    # Тест 2: Прогнозирование одного тикера
    test_single_ticker_prediction()
    
    if success1:
        print("\n✅ Все тесты пройдены успешно!")
    else:
        print("\n❌ Некоторые тесты не пройдены")
