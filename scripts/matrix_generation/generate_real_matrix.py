#!/usr/bin/env python3
"""
Генерация реальной матрицы прогнозов 19×21 с использованием обученных моделей
"""

import os
import sys
import time
import pandas as pd
import numpy as np
from typing import List, Dict

from core.data_loader import DataLoader
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from core.main_with_timesfm_tft import MVPFinancialForecaster

def generate_real_matrix_predictions():
    """Генерация реальной матрицы прогнозов с обученными моделями"""
    print("🔮 Генерация реальной матрицы прогнозов 19×21")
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
    
    # Проверяем артефакты
    artifacts_dir = "artifacts"
    available_artifacts = [f.replace("_artifacts.pkl", "") for f in os.listdir(artifacts_dir) if f.endswith("_artifacts.pkl")]
    print(f"🎯 Доступно артефактов: {len(available_artifacts)}")
    print(f"   Артефакты: {available_artifacts}")
    
    # Создаем матрицу результатов
    days = [f"t+{d}" for d in range(21)]  # t+0 до t+20
    results_matrix = []
    
    start_time = time.time()
    
    for i, symbol in enumerate(available_tickers, 1):
        print(f"\n[{i}/{len(available_tickers)}] Обработка {symbol}...")
        
        try:
            # Проверяем наличие артефактов
            if symbol not in available_artifacts:
                print(f"   ⚠️ Артефакты для {symbol} не найдены, заполняем нулями")
                row = [0.0] * 21
                results_matrix.append([symbol] + row)
                continue
            
            # Фильтруем данные по символу
            symbol_candles = market_data[market_data['Symbol'] == symbol] if 'Symbol' in market_data.columns else market_data
            symbol_news = news_data[news_data['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in news_data.columns else news_data
            
            if len(symbol_candles) == 0:
                print(f"   ⚠️ Нет данных для {symbol}, заполняем нулями")
                row = [0.0] * 21
                results_matrix.append([symbol] + row)
                continue
            
            # Создаем прогнозист
            forecaster = MVPFinancialForecaster(symbol=symbol)
            
            # Загружаем артефакты
            forecaster.load_artifacts()
            
            # Получаем прогнозы
            predictions = forecaster.predict_mode(symbol_candles, symbol_news)
            
            # Извлекаем полный горизонт прогнозов
            if 'full_horizon_returns' in predictions:
                row = predictions['full_horizon_returns'].tolist()
                print(f"   ✅ Получен полный горизонт: {len(row)} значений")
            else:
                # Fallback к MVP прогнозам
                print(f"   ⚠️ Полный горизонт не найден, используем MVP прогнозы")
                row = [0.0] * 21
                row[1] = predictions.get('r_t_plus_1', 0.0)
                row[20] = predictions.get('R_t_plus_20', 0.0)
            
            # Добавляем символ в начало строки
            results_matrix.append([symbol] + row)
            
            print(f"   📈 Прогнозы: t+1={row[1]:.6f}, t+20={row[20]:.6f}")
            
        except Exception as e:
            print(f"   ❌ Ошибка для {symbol}: {e}")
            # Заполняем нулями при ошибке
            results_matrix.append([symbol] + [0.0] * 21)
    
    generation_time = time.time() - start_time
    
    # Создаем DataFrame
    columns = ['symbol'] + days
    matrix_df = pd.DataFrame(results_matrix, columns=columns)
    
    print(f"\n✅ Матрица прогнозов создана за {generation_time:.2f} сек")
    print(f"📊 Размер матрицы: {matrix_df.shape[0]} тикеров × {matrix_df.shape[1]-1} дней")
    
    # Показываем результаты
    print("\n📈 Результаты матрицы прогнозов:")
    print(matrix_df.to_string(index=False, float_format='%.6f'))
    
    # Статистика
    print(f"\n📊 Статистика матрицы:")
    print(f"   Средняя доходность t+1: {matrix_df['t+1'].mean():.6f}")
    print(f"   Средняя доходность t+20: {matrix_df['t+20'].mean():.6f}")
    print(f"   Диапазон доходностей: {matrix_df.iloc[:, 1:].min().min():.6f} до {matrix_df.iloc[:, 1:].max().max():.6f}")
    
    # Проверяем ненулевые значения
    non_zero_count = (matrix_df.iloc[:, 1:] != 0).sum().sum()
    total_values = matrix_df.shape[0] * (matrix_df.shape[1] - 1)
    print(f"   Ненулевых значений: {non_zero_count} из {total_values} ({non_zero_count/total_values*100:.1f}%)")
    
    # Сохраняем матрицу
    output_path = os.path.join("data", "predictions", "real_matrix_predictions.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    matrix_df.to_csv(output_path, index=False)
    
    print(f"\n💾 Матрица сохранена: {output_path}")
    
    return matrix_df

def analyze_matrix_predictions(matrix_df: pd.DataFrame):
    """Анализ матрицы прогнозов"""
    print("\n🔍 Детальный анализ матрицы прогнозов")
    print("-" * 50)
    
    # Анализ по тикерам
    print("📊 Топ-5 тикеров по доходности t+20:")
    top_tickers = matrix_df.nlargest(5, 't+20')[['symbol', 't+20']]
    print(top_tickers.to_string(index=False, float_format='%.6f'))
    
    print("\n📊 Худшие 5 тикеров по доходности t+20:")
    bottom_tickers = matrix_df.nsmallest(5, 't+20')[['symbol', 't+20']]
    print(bottom_tickers.to_string(index=False, float_format='%.6f'))
    
    # Анализ по дням
    print("\n📈 Средняя доходность по дням:")
    daily_means = matrix_df.iloc[:, 1:].mean()
    for i, (day, mean_return) in enumerate(daily_means.items()):
        if i % 5 == 0:
            print()
        print(f"{day}: {mean_return:.6f}", end="  ")
    print()
    
    # Корреляция между днями
    print(f"\n🔗 Корреляция t+1 и t+20: {matrix_df['t+1'].corr(matrix_df['t+20']):.4f}")
    
    # Волатильность по тикерам
    print("\n📊 Волатильность по тикерам (стд. откл. по всем дням):")
    volatility = matrix_df.iloc[:, 1:].std(axis=1)
    volatility_df = pd.DataFrame({
        'symbol': matrix_df['symbol'],
        'volatility': volatility
    }).sort_values('volatility', ascending=False)
    print(volatility_df.head(10).to_string(index=False, float_format='%.6f'))

def main():
    print("🚀 Генерация реальной матрицы прогнозов 19×21")
    
    # Генерируем матрицу
    matrix_df = generate_real_matrix_predictions()
    
    if matrix_df is not None:
        # Анализируем результаты
        analyze_matrix_predictions(matrix_df)
        
        print("\n✅ Генерация матрицы завершена успешно!")
    else:
        print("\n❌ Не удалось сгенерировать матрицу")

if __name__ == "__main__":
    main()
