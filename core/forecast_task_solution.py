#!/usr/bin/env python3
"""
Решение задачи "Прогноз движения цены с учётом временных рядов и новостного контекста"
Согласно техническому заданию:
- MVP выходы: r̂t+1, R̂t+20, p↑i (вероятность роста)
- Обучение только на данных до 8 сентября 2024
- Тестирование на данных после 8 сентября 2024
- Метрики: MAE, Brier, DA с нормализацией
- Время выполнения: ≤ 60 минут
"""

import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple

from data_loader import DataLoader
from main_with_timesfm_tft import MVPFinancialForecaster
from evaluation_metrics import MVP_EvaluationMetrics

class ForecastTaskSolution:
    """Основной класс для решения задачи прогнозирования"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.loader = DataLoader(data_dir)
        self.evaluator = MVP_EvaluationMetrics()
        self.results = {}
        
    def load_and_split_data(self):
        """Загрузка и разделение данных согласно ТЗ"""
        print("📊 Загрузка данных из папки new_data...")
        
        # Загружаем новые данные
        candles_df, news_df = self.loader.load_new_data()
        
        # Разделяем по дате 8 сентября 2024 (согласно ТЗ)
        train_candles, test_candles, train_news, test_news = self.loader.split_data_by_date(
            candles_df, news_df, "2024-09-08"
        )
        
        print(f"✅ Данные разделены согласно ТЗ:")
        print(f"   Обучающие (до 8 сентября): свечи {len(train_candles)}, новости {len(train_news)}")
        print(f"   Тестовые (после 8 сентября): свечи {len(test_candles)}, новости {len(test_news)}")
        
        return train_candles, test_candles, train_news, test_news
    
    def get_available_tickers(self, candles_df: pd.DataFrame) -> List[str]:
        """Получение списка доступных тикеров"""
        if 'Symbol' in candles_df.columns:
            return sorted(candles_df['Symbol'].unique())
        else:
            return ["AAPL"]  # Fallback
    
    def train_models(self, train_candles: pd.DataFrame, train_news: pd.DataFrame) -> Dict:
        """Обучение моделей на данных до 8 сентября"""
        print("\n🧠 ОБУЧЕНИЕ МОДЕЛЕЙ (данные до 8 сентября 2024)")
        print("="*60)
        
        tickers = self.get_available_tickers(train_candles)
        print(f"📊 Найдено {len(tickers)} тикеров: {tickers}")
        
        training_results = {}
        start_time = time.time()
        
        for i, symbol in enumerate(tickers, 1):
            print(f"\n[{i}/{len(tickers)}] Обучение модели для {symbol}")
            print("-" * 40)
            
            try:
                # Фильтруем данные по символу
                symbol_candles = train_candles[train_candles['Symbol'] == symbol] if 'Symbol' in train_candles.columns else train_candles
                symbol_news = train_news[train_news['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in train_news.columns else train_news
                
                if len(symbol_candles) == 0:
                    print(f"⚠️ Нет данных для {symbol}, пропускаем")
                    continue
                
                # Инициализируем прогнозиста
                forecaster = MVPFinancialForecaster(symbol=symbol)
                
                # Обучение
                symbol_start = time.time()
                result = forecaster.train_mode(symbol_candles, symbol_news)
                symbol_time = time.time() - symbol_start
                
                training_results[symbol] = {
                    'status': 'success',
                    'training_time': symbol_time,
                    'data_points': len(symbol_candles),
                    'test_results': result.get('test_results', {})
                }
                
                print(f"✅ {symbol}: обучен за {symbol_time:.1f} сек, {len(symbol_candles)} точек данных")
                
            except Exception as e:
                print(f"❌ Ошибка обучения {symbol}: {e}")
                training_results[symbol] = {
                    'status': 'error',
                    'error': str(e),
                    'training_time': 0,
                    'data_points': 0
                }
        
        total_training_time = time.time() - start_time
        print(f"\n⏱️ Общее время обучения: {total_training_time:.1f} сек")
        
        return training_results
    
    def test_models(self, test_candles: pd.DataFrame, test_news: pd.DataFrame) -> Dict:
        """Тестирование моделей на данных после 8 сентября"""
        print("\n🧪 ТЕСТИРОВАНИЕ МОДЕЛЕЙ (данные после 8 сентября 2024)")
        print("="*60)
        
        tickers = self.get_available_tickers(test_candles)
        test_results = {}
        all_predictions = []
        
        for i, symbol in enumerate(tickers, 1):
            print(f"\n[{i}/{len(tickers)}] Тестирование модели для {symbol}")
            print("-" * 40)
            
            try:
                # Проверяем существование артефактов
                artifact_path = f"artifacts/{symbol}_artifacts.pkl"
                if not os.path.exists(artifact_path):
                    print(f"⚠️ Артефакты для {symbol} не найдены, пропускаем")
                    continue
                
                # Фильтруем тестовые данные по символу
                symbol_test_candles = test_candles[test_candles['Symbol'] == symbol] if 'Symbol' in test_candles.columns else test_candles
                symbol_test_news = test_news[test_news['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in test_news.columns else test_news
                
                if len(symbol_test_candles) == 0:
                    print(f"⚠️ Нет тестовых данных для {symbol}, пропускаем")
                    continue
                
                # Инициализируем прогнозиста и загружаем артефакты
                forecaster = MVPFinancialForecaster(symbol=symbol)
                forecaster.load_artifacts()
                
                # Прогнозирование
                symbol_start = time.time()
                predictions = forecaster.predict_mode(symbol_test_candles, symbol_test_news)
                symbol_time = time.time() - symbol_start
                
                # Выводим результаты согласно ТЗ
                print(f"📈 Прогнозы для {symbol} (MVP выходы):")
                print(f"   r̂t+1 (доходность завтра): {predictions['r_t_plus_1']:.6f}")
                print(f"   R̂t+20 (доходность за 20 дней): {predictions['R_t_plus_20']:.6f}")
                print(f"   p↑1 (вероятность роста завтра): {predictions['P_t_plus_1']:.4f}")
                print(f"   p↑20 (вероятность роста за 20 дней): {predictions['P_t_plus_20']:.4f}")
                
                test_results[symbol] = {
                    'status': 'success',
                    'predict_time': symbol_time,
                    'test_data_points': len(symbol_test_candles),
                    'predictions': predictions
                }
                
                all_predictions.append(predictions)
                print(f"✅ {symbol}: протестирован за {symbol_time:.1f} сек")
                
            except Exception as e:
                print(f"❌ Ошибка тестирования {symbol}: {e}")
                test_results[symbol] = {
                    'status': 'error',
                    'error': str(e),
                    'predict_time': 0,
                    'test_data_points': 0
                }
        
        return test_results, all_predictions
    
    def save_predictions_csv(self, predictions: List[Dict], filename: str = "forecast_predictions.csv"):
        """Сохранение прогнозов в CSV согласно ТЗ"""
        results = []
        
        for pred in predictions:
            result_row = {
                'symbol': pred['symbol'],
                'r_t_plus_1': pred['r_t_plus_1'],      # r̂t+1
                'R_t_plus_20': pred['R_t_plus_20'],    # R̂t+20
                'P_t_plus_1': pred['P_t_plus_1'],      # p↑1
                'P_t_plus_20': pred['P_t_plus_20']     # p↑20
            }
            results.append(result_row)
        
        df = pd.DataFrame(results)
        output_path = os.path.join(self.data_dir, "predictions", filename)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        
        print(f"📄 Прогнозы сохранены: {output_path}")
        print(f"📊 Формат CSV согласно ТЗ:")
        print(df.to_string(index=False))
        
        return df
    
    def run_full_pipeline(self):
        """Запуск полного пайплайна согласно ТЗ"""
        print("🚀 ЗАПУСК РЕШЕНИЯ ЗАДАЧИ ПРОГНОЗИРОВАНИЯ")
        print("📋 Согласно техническому заданию:")
        print("   - MVP выходы: r̂t+1, R̂t+20, p↑i")
        print("   - Обучение только на данных до 8 сентября 2024")
        print("   - Тестирование на данных после 8 сентября 2024")
        print("   - Время выполнения: ≤ 60 минут")
        print("="*60)
        
        pipeline_start = time.time()
        
        # 1. Загрузка и разделение данных
        train_candles, test_candles, train_news, test_news = self.load_and_split_data()
        
        # 2. Обучение моделей
        training_results = self.train_models(train_candles, train_news)
        
        # 3. Тестирование моделей
        test_results, predictions = self.test_models(test_candles, test_news)
        
        # 4. Сохранение результатов
        if predictions:
            predictions_df = self.save_predictions_csv(predictions)
        
        # 5. Итоговая статистика
        pipeline_time = time.time() - pipeline_start
        
        print(f"\n🎯 ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
        print("="*60)
        print(f"⏱️ Общее время выполнения: {pipeline_time:.1f} сек ({pipeline_time/60:.1f} мин)")
        
        successful_training = sum(1 for r in training_results.values() if r['status'] == 'success')
        successful_testing = sum(1 for r in test_results.values() if r['status'] == 'success')
        
        print(f"✅ Успешно обучено: {successful_training} моделей")
        print(f"✅ Успешно протестировано: {successful_testing} моделей")
        
        if pipeline_time > 3600:  # 60 минут
            print(f"⚠️ ПРЕВЫШЕНО ОГРАНИЧЕНИЕ ВРЕМЕНИ: {pipeline_time/60:.1f} мин > 60 мин")
        else:
            print(f"✅ ОГРАНИЧЕНИЕ ВРЕМЕНИ СОБЛЮДЕНО: {pipeline_time/60:.1f} мин ≤ 60 мин")
        
        return {
            'pipeline_time': pipeline_time,
            'training_results': training_results,
            'test_results': test_results,
            'predictions': predictions
        }

def main():
    parser = argparse.ArgumentParser(description='Решение задачи прогнозирования согласно ТЗ')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Директория с данными')
    parser.add_argument('--mode', choices=['full', 'train', 'test'], default='full',
                       help='Режим работы: full (полный пайплайн), train (только обучение), test (только тестирование)')
    
    args = parser.parse_args()
    
    solution = ForecastTaskSolution(data_dir=args.data_dir)
    
    if args.mode == 'full':
        solution.run_full_pipeline()
    elif args.mode == 'train':
        train_candles, _, train_news, _ = solution.load_and_split_data()
        solution.train_models(train_candles, train_news)
    elif args.mode == 'test':
        _, test_candles, _, test_news = solution.load_and_split_data()
        solution.test_models(test_candles, test_news)

if __name__ == "__main__":
    main()
