#!/usr/bin/env python3
"""
Скрипт для продолжения обучения всех моделей на новых данных до 8 сентября 2024
"""

import os
import sys
import time
import argparse
import pandas as pd
from typing import List

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.data_loader import DataLoader
from core.main_with_timesfm_tft import MVPFinancialForecaster

def continue_training_all_models(data_dir: str = "data", 
                                learning_rate: float = 0.0001, 
                                epochs: int = 50):
    """
    Продолжение обучения всех существующих моделей на новых данных до 8 сентября 2024
    
    Args:
        data_dir: Директория с данными
        learning_rate: Скорость обучения для продолжения
        epochs: Количество эпох для продолжения обучения
    """
    print("🔄 Запуск продолжения обучения всех моделей...")
    print(f"📅 Обучение только на данных ДО 8 сентября 2024")
    print(f"⚙️ Параметры: lr={learning_rate}, epochs={epochs}")
    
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
    
    # Получаем список всех тикеров из обучающих данных
    if 'Symbol' in train_candles.columns:
        tickers = sorted(train_candles['Symbol'].unique())
    else:
        print("❌ Колонка Symbol не найдена в данных свечей")
        return
    
    print(f"📊 Найдено {len(tickers)} тикеров для продолжения обучения: {tickers}")
    
    # Проверяем существующие артефакты
    artifacts_dir = "artifacts"
    existing_models = []
    for ticker in tickers:
        artifact_path = os.path.join(artifacts_dir, f"{ticker}_artifacts.pkl")
        if os.path.exists(artifact_path):
            existing_models.append(ticker)
    
    print(f"🔍 Найдено {len(existing_models)} существующих моделей: {existing_models}")
    
    if not existing_models:
        print("❌ Не найдено существующих моделей для продолжения обучения")
        print("   Сначала выполните полное обучение: python main_with_timesfm_tft.py --mode train")
        return
    
    # Продолжение обучения для каждой модели
    results = []
    for i, symbol in enumerate(existing_models, 1):
        print(f"\n{'='*60}")
        print(f"🔄 [{i}/{len(existing_models)}] Продолжение обучения для {symbol}")
        print(f"{'='*60}")
        
        try:
            # Фильтруем данные по символу
            symbol_train_candles = train_candles[train_candles['Symbol'] == symbol] if 'Symbol' in train_candles.columns else train_candles
            symbol_train_news = train_news[train_news['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in train_news.columns else train_news
            
            if len(symbol_train_candles) == 0:
                print(f"⚠️ Нет данных для {symbol}, пропускаем")
                continue
            
            # Инициализируем прогнозиста
            forecaster = MVPFinancialForecaster(symbol=symbol)
            
            # Загружаем существующие артефакты
            forecaster.load_artifacts()
            
            # Продолжаем обучение
            start_time = time.time()
            forecaster.continue_training(
                symbol_train_candles, 
                symbol_train_news,
                learning_rate=learning_rate,
                epochs=epochs
            )
            
            training_time = time.time() - start_time
            print(f"✅ Продолжение обучения для {symbol} завершено за {training_time:.1f} сек")
            
            results.append({
                'symbol': symbol,
                'status': 'success',
                'training_time': training_time,
                'data_points': len(symbol_train_candles)
            })
            
        except Exception as e:
            print(f"❌ Ошибка при продолжении обучения для {symbol}: {e}")
            results.append({
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'training_time': 0,
                'data_points': 0
            })
    
    # Сохранение результатов
    results_df = pd.DataFrame(results)
    results_path = os.path.join(data_dir, "predictions", "continue_training_results.csv")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    results_df.to_csv(results_path, index=False)
    
    # Статистика
    successful = results_df[results_df['status'] == 'success']
    failed = results_df[results_df['status'] == 'error']
    
    print(f"\n{'='*60}")
    print(f"📊 ИТОГИ ПРОДОЛЖЕНИЯ ОБУЧЕНИЯ")
    print(f"{'='*60}")
    print(f"✅ Успешно обновлено: {len(successful)} моделей")
    print(f"❌ Ошибок: {len(failed)} моделей")
    print(f"⏱️ Общее время: {results_df['training_time'].sum():.1f} сек")
    print(f"📄 Результаты сохранены: {results_path}")
    
    if len(failed) > 0:
        print(f"\n❌ Модели с ошибками:")
        for _, row in failed.iterrows():
            print(f"   {row['symbol']}: {row['error']}")
    
    if len(successful) > 0:
        print(f"\n✅ Успешно обновленные модели:")
        for _, row in successful.iterrows():
            print(f"   {row['symbol']}: {row['data_points']} точек данных, {row['training_time']:.1f} сек")

def main():
    parser = argparse.ArgumentParser(description='Продолжение обучения всех моделей на новых данных')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Директория с данными')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                       help='Скорость обучения для продолжения')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Количество эпох для продолжения обучения')
    parser.add_argument('--symbols', type=str, nargs='+', default=None,
                       help='Список символов для продолжения обучения (по умолчанию все)')
    
    args = parser.parse_args()
    
    print("🚀 Запуск продолжения обучения моделей...")
    print(f"📁 Директория данных: {args.data_dir}")
    print(f"⚙️ Скорость обучения: {args.learning_rate}")
    print(f"🔄 Эпох: {args.epochs}")
    
    continue_training_all_models(
        data_dir=args.data_dir,
        learning_rate=args.learning_rate,
        epochs=args.epochs
    )

if __name__ == "__main__":
    main()
