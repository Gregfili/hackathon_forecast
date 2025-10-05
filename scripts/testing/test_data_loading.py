#!/usr/bin/env python3
"""
Тест загрузки и разделения новых данных
"""

from data_loader import DataLoader

def test_data_loading():
    print("🧪 Тестирование загрузки новых данных...")
    
    try:
        # Создаем загрузчик
        loader = DataLoader()
        print("✅ DataLoader создан")
        
        # Загружаем новые данные
        candles, news = loader.load_new_data()
        print("✅ Новые данные загружены")
        
        # Разделяем по дате
        train_candles, test_candles, train_news, test_news = loader.split_data_by_date(candles, news)
        print("✅ Данные разделены по дате 8 сентября 2024")
        
        print(f"\n📊 Результаты разделения:")
        print(f"   Обучающие данные: свечи {len(train_candles)}, новости {len(train_news)}")
        print(f"   Тестовые данные: свечи {len(test_candles)}, новости {len(test_news)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return False

if __name__ == "__main__":
    success = test_data_loading()
    if success:
        print("\n✅ Тест пройден успешно!")
    else:
        print("\n❌ Тест не пройден!")
