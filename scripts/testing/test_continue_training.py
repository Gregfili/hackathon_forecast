#!/usr/bin/env python3
"""
Тест продолжения обучения на одном символе
"""

from core.data_loader import DataLoader
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from core.main_with_timesfm_tft import MVPFinancialForecaster

def test_continue_training():
    print("🧪 Тестирование продолжения обучения...")
    
    try:
        # Загружаем данные
        loader = DataLoader()
        candles, news = loader.load_new_data()
        train_candles, test_candles, train_news, test_news = loader.split_data_by_date(candles, news)
        
        # Выбираем первый доступный символ
        if 'Symbol' in train_candles.columns:
            symbol = train_candles['Symbol'].iloc[0]
            print(f"📊 Тестируем на символе: {symbol}")
        else:
            print("❌ Колонка Symbol не найдена")
            return False
        
        # Фильтруем данные по символу
        symbol_train_candles = train_candles[train_candles['Symbol'] == symbol]
        symbol_train_news = train_news[train_news['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in train_news.columns else train_news
        
        print(f"📊 Данные для обучения: свечи {len(symbol_train_candles)}, новости {len(symbol_train_news)}")
        
        # Проверяем существование артефактов
        import os
        artifact_path = f"artifacts/{symbol}_artifacts.pkl"
        if not os.path.exists(artifact_path):
            print(f"❌ Артефакты для {symbol} не найдены. Сначала выполните полное обучение.")
            return False
        
        # Инициализируем прогнозиста
        forecaster = MVPFinancialForecaster(symbol=symbol)
        
        # Загружаем существующие артефакты
        forecaster.load_artifacts()
        print("✅ Артефакты загружены")
        
        # Продолжаем обучение
        print("🔄 Начинаем продолжение обучения...")
        forecaster.continue_training(
            symbol_train_candles, 
            symbol_train_news,
            learning_rate=0.0001,
            epochs=10  # Меньше эпох для теста
        )
        
        print("✅ Продолжение обучения завершено успешно!")
        
        # Тестируем на тестовых данных
        symbol_test_candles = test_candles[test_candles['Symbol'] == symbol] if 'Symbol' in test_candles.columns else test_candles
        symbol_test_news = test_news[test_news['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in test_news.columns else test_news
        
        if len(symbol_test_candles) > 0:
            print("🔮 Тестируем на данных после 8 сентября...")
            predictions = forecaster.predict_mode(symbol_test_candles, symbol_test_news)
            
            print(f"📈 Прогнозы для {symbol}:")
            print(f"   r̂t+1: {predictions['r_t_plus_1']:.4f}")
            print(f"   R̂t+20: {predictions['R_t_plus_20']:.4f}")
            print(f"   Pit+1: {predictions['P_t_plus_1']:.3f}")
            print(f"   Pit+20: {predictions['P_t_plus_20']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_continue_training()
    if success:
        print("\n✅ Тест продолжения обучения пройден успешно!")
    else:
        print("\n❌ Тест продолжения обучения не пройден!")
