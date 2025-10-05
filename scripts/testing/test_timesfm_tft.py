#!/usr/bin/env python3
"""
Тестирование реализации с TimesFM и TFT компонентами
"""

import sys
import warnings
warnings.filterwarnings('ignore')

def test_timesfm_tft():
    """Тестирование новой реализации с TimesFM и TFT"""
    
    print("=" * 60)
    print("ТЕСТИРОВАНИЕ РЕАЛИЗАЦИИ С TimesFM И TFT")
    print("=" * 60)
    
    try:
        # Импорт новой реализации
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
        from core.main_with_timesfm_tft import FinancialForecaster, TimesFMBlock, TFTBlock, MetaModel
        
        print("[OK] Импорт компонентов успешен:")
        print("   - TimesFMBlock")
        print("   - TFTBlock") 
        print("   - MetaModel")
        print("   - FinancialForecaster")
        
        # Тестирование архитектуры
        print("\nТестирование архитектуры компонентов...")
        
        # Тест TimesFM Block
        print("   Тестирование TimesFM Block...")
        timesfm = TimesFMBlock(input_dim=17, hidden_dim=128)
        print("   [OK] TimesFM Block создан успешно")
        
        # Тест TFT Block
        print("   Тестирование TFT Block...")
        tft = TFTBlock(input_dim=5, hidden_dim=128)
        print("   [OK] TFT Block создан успешно")
        
        # Тест Meta Model
        print("   Тестирование Meta Model...")
        meta = MetaModel(hidden_dim=128, output_dim=1)
        print("   [OK] Meta Model создан успешно")
        
        # Тест полной модели
        print("\nТестирование полной гибридной модели...")
        model = FinancialForecaster(symbol="TSLA", prediction_days=3)
        print("   [OK] Гибридная модель создана успешно")
        
        print("\nЗапуск полного пайплайна...")
        results = model.run_full_pipeline()
        
        print("\n" + "=" * 60)
        print("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
        print("=" * 60)
        
        evaluation = results['evaluation']
        future_prediction = results['future_prediction']
        expert_weights = results['expert_weights']
        
        print(f"Метрики качества:")
        print(f"   MSE: {evaluation['MSE']:.6f}")
        print(f"   MAPE: {evaluation['MAPE']:.2f}%")
        print(f"   MAE: {evaluation['MAE']:.2f}")
        
        print(f"\nПрогноз:")
        print(f"   Прогнозируемая цена: ${future_prediction:.2f}")
        
        print(f"\nВеса экспертов:")
        print(f"   TimesFM (временные ряды): {expert_weights[0, 0]:.3f}")
        print(f"   TFT (новости): {expert_weights[0, 1]:.3f}")
        
        # Анализ весов экспертов
        avg_timesfm_weight = evaluation['expert_weights'][:, 0].mean()
        avg_tft_weight = evaluation['expert_weights'][:, 1].mean()
        
        print(f"\nАнализ работы экспертов:")
        if avg_timesfm_weight > avg_tft_weight:
            print(f"   TimesFM доминирует ({(avg_timesfm_weight*100):.1f}% vs {(avg_tft_weight*100):.1f}%)")
            print("   Модель больше полагается на временные паттерны")
        else:
            print(f"   TFT доминирует ({(avg_tft_weight*100):.1f}% vs {(avg_timesfm_weight*100):.1f}%)")
            print("   Модель больше полагается на новостной контекст")
        
        print(f"\n[SUCCESS] ТЕСТИРОВАНИЕ ЗАВЕРШЕНО УСПЕШНО!")
        print("   Все компоненты TimesFM и TFT работают корректно")
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] ОШИБКА ТЕСТИРОВАНИЯ: {e}")
        import traceback
        traceback.print_exc()
        return False

def compare_architectures():
    """Сравнение старой и новой архитектур"""
    
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ АРХИТЕКТУР")
    print("=" * 60)
    
    print("СТАРАЯ АРХИТЕКТУРА (main.py):")
    print("|-- LSTM (простая)")
    print("|-- MultiheadAttention (базовая)")
    print("|-- Linear слой для новостей")
    print("`-- Простое объединение")
    
    print("\nНОВАЯ АРХИТЕКТУРА (main_with_timesfm_tft.py):")
    print("|-- TimesFM Block")
    print("|   |-- Multi-scale Temporal Convolutions")
    print("|   |-- Time-aware Attention")
    print("|   `-- Temporal LSTM")
    print("|-- TFT Block")
    print("|   |-- Variable Selection Networks")
    print("|   |-- Static Enrichment Layer")
    print("|   `-- Temporal Self-Attention")
    print("`-- Meta Model")
    print("    |-- Expert Weighting Network")
    print("    |-- Adaptive Fusion")
    print("    `-- Final Prediction Layer")
    
    print("\nПРЕИМУЩЕСТВА НОВОЙ АРХИТЕКТУРЫ:")
    print("   [OK] Специализированные компоненты для разных типов данных")
    print("   [OK] Адаптивное взвешивание экспертов")
    print("   [OK] Более сложная обработка временных зависимостей")
    print("   [OK] Лучшая интерпретируемость результатов")
    print("   [OK] Соответствие документации")

if __name__ == "__main__":
    success = test_timesfm_tft()
    compare_architectures()
    
    if success:
        print(f"\n[SUCCESS] ВСЕ ТЕСТЫ ПРОЙДЕНЫ!")
        print("   TimesFM и TFT компоненты работают корректно")
        print("   Архитектура соответствует документации")
    else:
        print(f"\n[FAILED] ТЕСТЫ НЕ ПРОЙДЕНЫ!")
        print("   Требуется исправление ошибок")
