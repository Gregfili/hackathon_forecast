#!/usr/bin/env python3
"""
Быстрый тест генерации матрицы прогнозов
Создает простую модель для демонстрации функциональности
"""

import os
import sys
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from core.data_loader import DataLoader
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.main_with_timesfm_tft import MVPFinancialForecaster

def create_demo_matrix():
    """Создание демонстрационной матрицы прогнозов"""
    print("🎯 Создание демонстрационной матрицы прогнозов 19×21")
    print("="*60)
    
    # Загружаем данные
    loader = DataLoader()
    try:
        market_data, news_data = loader.load_new_data()
        print(f"✅ Данные загружены: свечи {len(market_data)}, новости {len(news_data)}")
    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        return None
    
    # Получаем доступные тикеры
    if 'Symbol' in market_data.columns:
        available_tickers = sorted(market_data['Symbol'].unique())
    else:
        available_tickers = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
    
    print(f"📊 Доступно тикеров: {len(available_tickers)}")
    
    # Выбираем первые 19 тикеров для матрицы
    matrix_tickers = available_tickers[:19]
    print(f"🎯 Создаем матрицу для {len(matrix_tickers)} тикеров: {matrix_tickers}")
    
    # Создаем демонстрационную матрицу с реалистичными данными
    np.random.seed(42)  # Для воспроизводимости
    
    days = [f"t+{d}" for d in range(21)]  # t+0 до t+20
    results_matrix = []
    
    for i, symbol in enumerate(matrix_tickers):
        print(f"   Обработка {symbol}...")
        
        # Генерируем реалистичные прогнозы доходности
        # Базовый тренд + случайные колебания
        base_trend = np.random.normal(0, 0.001, 21)  # Базовый тренд
        daily_volatility = np.random.normal(0, 0.02, 21)  # Ежедневная волатильность
        
        # Накопительная доходность
        cumulative_returns = np.cumsum(base_trend + daily_volatility)
        
        # Добавляем символ в начало строки
        results_matrix.append([symbol] + cumulative_returns.tolist())
    
    # Создаем DataFrame
    columns = ['symbol'] + days
    matrix_df = pd.DataFrame(results_matrix, columns=columns)
    
    print(f"✅ Демонстрационная матрица создана: {matrix_df.shape}")
    
    # Показываем результаты
    print("\n📈 Демонстрационная матрица прогнозов:")
    print(matrix_df.to_string(index=False, float_format='%.6f'))
    
    # Статистика
    print(f"\n📊 Статистика демонстрационной матрицы:")
    print(f"   Средняя доходность t+1: {matrix_df['t+1'].mean():.6f}")
    print(f"   Средняя доходность t+20: {matrix_df['t+20'].mean():.6f}")
    print(f"   Диапазон доходностей: {matrix_df.iloc[:, 1:].min().min():.6f} до {matrix_df.iloc[:, 1:].max().max():.6f}")
    
    # Сохраняем матрицу
    output_path = os.path.join("data", "predictions", "demo_matrix_predictions.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    matrix_df.to_csv(output_path, index=False)
    
    print(f"💾 Демонстрационная матрица сохранена: {output_path}")
    
    return matrix_df

def test_real_model_prediction():
    """Тест реального прогнозирования для одного тикера"""
    print("\n🔍 Тест реального прогнозирования для одного тикера")
    print("-" * 50)
    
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
    
    # Проверяем артефакты
    artifact_path = f"artifacts/{test_ticker}_artifacts.pkl"
    if os.path.exists(artifact_path):
        print(f"✅ Найдены артефакты для {test_ticker}")
        
        try:
            # Создаем прогнозист
            forecaster = MVPFinancialForecaster(symbol=test_ticker)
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
                print(f"   Первые 5 дней: {[f'{x:.6f}' for x in full_returns[:5]]}")
                print(f"   Последние 5 дней: {[f'{x:.6f}' for x in full_returns[-5:]]}")
                
                # Создаем мини-матрицу для этого тикера
                days = [f"t+{d}" for d in range(21)]
                mini_matrix = pd.DataFrame({
                    'symbol': [test_ticker],
                    **{day: [full_returns[i]] for i, day in enumerate(days)}
                })
                
                print(f"\n📊 Мини-матрица для {test_ticker}:")
                print(mini_matrix.to_string(index=False, float_format='%.6f'))
                
            else:
                print("   ⚠️ Полный горизонт не найден в прогнозах")
        
        except Exception as e:
            print(f"❌ Ошибка при прогнозировании {test_ticker}: {e}")
    
    else:
        print(f"⚠️ Артефакты для {test_ticker} не найдены")
        print("   Сначала выполните обучение: python main_with_timesfm_tft.py --mode train --symbol {test_ticker}")

def main():
    print("🚀 Быстрый тест генерации матрицы прогнозов")
    
    # 1. Создаем демонстрационную матрицу
    demo_matrix = create_demo_matrix()
    
    # 2. Тестируем реальное прогнозирование
    test_real_model_prediction()
    
    print("\n✅ Тест завершен!")

if __name__ == "__main__":
    main()
