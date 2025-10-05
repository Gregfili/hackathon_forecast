#!/usr/bin/env python3
"""
Скрипт для тестирования обновленных моделей на данных после 8 сентября 2024
"""

import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
from typing import List, Dict

from core.data_loader import DataLoader
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from core.main_with_timesfm_tft import MVPFinancialForecaster
from core.evaluation_metrics import MVP_EvaluationMetrics

def test_updated_models(data_dir: str = "data"):
    """
    Тестирование обновленных моделей на данных после 8 сентября 2024
    
    Args:
        data_dir: Директория с данными
    """
    print("🧪 Запуск тестирования обновленных моделей...")
    print(f"📅 Тестирование на данных ПОСЛЕ 8 сентября 2024")
    
    # Загружаем новые данные
    loader = DataLoader(data_dir)
    try:
        candles_df, news_df = loader.load_new_data()
        print(f"✅ Загружены новые данные: свечи {len(candles_df)}, новости {len(news_df)}")
    except FileNotFoundError as e:
        print(f"❌ Ошибка загрузки новых данных: {e}")
        return
    
    # Разделяем данные по дате 8 сентября 2024
    train_candles, test_candles, train_news, test_news = loader.split_data_by_date(
        candles_df, news_df, "2024-09-08"
    )
    
    # Получаем список всех тикеров из тестовых данных
    if 'Symbol' in test_candles.columns:
        tickers = sorted(test_candles['Symbol'].unique())
    else:
        print("❌ Колонка Symbol не найдена в данных свечей")
        return
    
    print(f"📊 Найдено {len(tickers)} тикеров для тестирования: {tickers}")
    
    # Проверяем существующие артефакты
    artifacts_dir = "artifacts"
    existing_models = []
    for ticker in tickers:
        artifact_path = os.path.join(artifacts_dir, f"{ticker}_artifacts.pkl")
        if os.path.exists(artifact_path):
            existing_models.append(ticker)
    
    print(f"🔍 Найдено {len(existing_models)} моделей для тестирования: {existing_models}")
    
    if not existing_models:
        print("❌ Не найдено моделей для тестирования")
        return
    
    # Тестирование каждой модели
    test_results = []
    all_predictions = []
    
    for i, symbol in enumerate(existing_models, 1):
        print(f"\n{'='*60}")
        print(f"🧪 [{i}/{len(existing_models)}] Тестирование модели для {symbol}")
        print(f"{'='*60}")
        
        try:
            # Фильтруем тестовые данные по символу
            symbol_test_candles = test_candles[test_candles['Symbol'] == symbol] if 'Symbol' in test_candles.columns else test_candles
            symbol_test_news = test_news[test_news['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in test_news.columns else test_news
            
            if len(symbol_test_candles) == 0:
                print(f"⚠️ Нет тестовых данных для {symbol}, пропускаем")
                continue
            
            # Инициализируем прогнозиста
            forecaster = MVPFinancialForecaster(symbol=symbol)
            
            # Загружаем артефакты
            forecaster.load_artifacts()
            
            # Выполняем прогнозирование
            start_time = time.time()
            predictions = forecaster.predict_mode(symbol_test_candles, symbol_test_news)
            predict_time = time.time() - start_time
            
            print(f"🔮 Прогнозы для {symbol}:")
            print(f"   r̂t+1 (доходность завтра): {predictions['r_t_plus_1']:.4f}")
            print(f"   R̂t+20 (доходность за 20 дней): {predictions['R_t_plus_20']:.4f}")
            print(f"   Pit+1 (вероятность роста завтра): {predictions['P_t_plus_1']:.3f}")
            print(f"   Pit+20 (вероятность роста за 20 дней): {predictions['P_t_plus_20']:.3f}")
            print(f"   Веса экспертов: TimesFM={predictions['expert_weights'][0]:.3f}, TFT={predictions['expert_weights'][1]:.3f}")
            
            # Сохраняем результаты
            test_results.append({
                'symbol': symbol,
                'status': 'success',
                'predict_time': predict_time,
                'test_data_points': len(symbol_test_candles),
                'r_t_plus_1': predictions['r_t_plus_1'],
                'R_t_plus_20': predictions['R_t_plus_20'],
                'P_t_plus_1': predictions['P_t_plus_1'],
                'P_t_plus_20': predictions['P_t_plus_20'],
                'timesfm_weight': predictions['expert_weights'][0],
                'tft_weight': predictions['expert_weights'][1]
            })
            
            all_predictions.append(predictions)
            
        except Exception as e:
            print(f"❌ Ошибка при тестировании для {symbol}: {e}")
            test_results.append({
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'predict_time': 0,
                'test_data_points': 0
            })
    
    # Сохранение результатов тестирования
    results_df = pd.DataFrame(test_results)
    results_path = os.path.join(data_dir, "predictions", "test_results_updated_models.csv")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    results_df.to_csv(results_path, index=False)
    
    # Сохранение прогнозов в формате MVP
    if all_predictions:
        forecaster = MVPFinancialForecaster()
        predictions_df = forecaster.save_predictions_to_csv(
            all_predictions, 
            os.path.join(data_dir, "predictions", "updated_models_predictions.csv")
        )
    
    # Статистика
    successful = results_df[results_df['status'] == 'success']
    failed = results_df[results_df['status'] == 'error']
    
    print(f"\n{'='*60}")
    print(f"📊 ИТОГИ ТЕСТИРОВАНИЯ ОБНОВЛЕННЫХ МОДЕЛЕЙ")
    print(f"{'='*60}")
    print(f"✅ Успешно протестировано: {len(successful)} моделей")
    print(f"❌ Ошибок: {len(failed)} моделей")
    print(f"⏱️ Общее время тестирования: {results_df['predict_time'].sum():.1f} сек")
    print(f"📄 Результаты сохранены: {results_path}")
    
    if len(successful) > 0:
        print(f"\n📈 СТАТИСТИКА ПРОГНОЗОВ:")
        print(f"   Средняя доходность t+1: {successful['r_t_plus_1'].mean():.4f}")
        print(f"   Средняя доходность t+20: {successful['R_t_plus_20'].mean():.4f}")
        print(f"   Средняя вероятность роста t+1: {successful['P_t_plus_1'].mean():.3f}")
        print(f"   Средняя вероятность роста t+20: {successful['P_t_plus_20'].mean():.3f}")
        print(f"   Средний вес TimesFM: {successful['timesfm_weight'].mean():.3f}")
        print(f"   Средний вес TFT: {successful['tft_weight'].mean():.3f}")
        
        print(f"\n✅ Успешно протестированные модели:")
        for _, row in successful.iterrows():
            print(f"   {row['symbol']}: {row['test_data_points']} тестовых точек, {row['predict_time']:.1f} сек")
    
    if len(failed) > 0:
        print(f"\n❌ Модели с ошибками:")
        for _, row in failed.iterrows():
            print(f"   {row['symbol']}: {row['error']}")

def main():
    parser = argparse.ArgumentParser(description='Тестирование обновленных моделей на новых данных')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Директория с данными')
    
    args = parser.parse_args()
    
    print("🚀 Запуск тестирования обновленных моделей...")
    print(f"📁 Директория данных: {args.data_dir}")
    
    test_updated_models(data_dir=args.data_dir)

if __name__ == "__main__":
    main()
