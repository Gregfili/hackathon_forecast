# MVP Financial Forecasting with TimesFM and TFT

## 📋 Описание

Гибридная модель финансового прогнозирования, использующая архитектуры **TimesFM** и **TFT** для прогнозирования доходности активов на горизонтах t+1 и t+20 дней с вероятностями роста.

## 🏗️ Структура проекта

```
hackathon_forecast1/
├── core/                          # Основные компоненты системы
│   ├── main_with_timesfm_tft.py   # Основная модель MVP
│   ├── forecast_task_solution.py  # Решение задачи прогнозирования
│   ├── data_loader.py             # Загрузчик данных
│   └── evaluation_metrics.py      # Метрики оценки
├── models/                        # Модели и обучение
│   ├── continue_training.py       # Продолжение обучения
│   ├── retrain_with_matrix_support.py  # Переобучение с матричной поддержкой
│   └── retrain_with_new_data.py   # Переобучение с новыми данными
├── dashboards/                    # Веб-интерфейсы и дашборды
│   ├── app_streamlit.py           # Streamlit дашборд
│   ├── matrix_forecast_dashboard.py  # Дашборд матричных прогнозов
│   └── final_matrix_dashboard.py  # Финальный дашборд
├── scripts/                       # Вспомогательные скрипты
│   ├── run_mvp.py                 # Пакетный запуск MVP
│   ├── analyze_data_split.py      # Анализ разделения данных
│   ├── quick_matrix_test.py       # Быстрое тестирование матриц
│   ├── matrix_generation/         # Генерация матриц
│   │   ├── generate_real_matrix.py
│   │   └── simple_matrix_generator.py
│   └── testing/                   # Тестовые файлы
│       ├── test_timesfm_tft.py
│       ├── test_data_loading.py
│       ├── test_matrix_generation.py
│       ├── test_continue_training.py
│       └── test_updated_models.py
├── config/                        # Конфигурационные файлы
│   ├── requirements.txt           # Зависимости Python
│   ├── setup_project.bat          # Скрипт настройки проекта
│   └── activate_env.bat           # Активация виртуальной среды
├── docs/                          # Документация
│   ├── README_MVP.md              # Основная документация MVP
│   ├── USAGE_GUIDE.md             # Руководство по использованию
│   ├── architecture_comparison.md # Сравнение архитектур
│   ├── hybrid_model_explanation.md # Объяснение гибридной модели
│   └── TIMESFM_TFT_ANALYSIS.md    # Анализ TimesFM и TFT
├── data/                          # Данные проекта
│   ├── raw/                       # Исходные данные
│   ├── processed/                 # Обработанные данные
│   ├── predictions/               # Результаты прогнозирования
│   ├── evaluation/                # Оценка результатов
│   └── visualizations/            # Графики и визуализации
├── artifacts/                     # Сохраненные модели
└── venv/                          # Виртуальная среда
```

## 🚀 Быстрый старт

### 1. Установка
```bash
# Клонирование репозитория
git clone <repository_url>
cd hackathon_forecast1

# Создание виртуальной среды
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Установка зависимостей
pip install -r config/requirements.txt
```

### 2. Запуск Streamlit дашборда
```bash
streamlit run dashboards/app_streamlit.py
```

### 3. Обучение модели
```bash
python core/main_with_timesfm_tft.py --mode train --symbol AAPL
```

### 4. Прогнозирование
```bash
python core/main_with_timesfm_tft.py --mode predict --symbol AAPL
```

### 5. Пакетный режим
```bash
python scripts/run_mvp.py --mode batch
```

## 🎯 Основные компоненты

### `/core/` - Основные компоненты системы
- **main_with_timesfm_tft.py** - Основная модель MVP с гибридной архитектурой
- **forecast_task_solution.py** - Решение задачи прогнозирования
- **data_loader.py** - Загрузчик и предобработка данных
- **evaluation_metrics.py** - Метрики оценки модели

### `/models/` - Модели и обучение
- **continue_training.py** - Продолжение обучения существующих моделей
- **retrain_with_matrix_support.py** - Переобучение с поддержкой матриц
- **retrain_with_new_data.py** - Переобучение на новых данных

### `/dashboards/` - Веб-интерфейсы
- **app_streamlit.py** - Основной Streamlit дашборд
- **matrix_forecast_dashboard.py** - Дашборд для матричных прогнозов
- **final_matrix_dashboard.py** - Финальный дашборд

### `/scripts/` - Вспомогательные скрипты
- **run_mvp.py** - Пакетный запуск для всех тикеров
- **analyze_data_split.py** - Анализ разделения данных
- **quick_matrix_test.py** - Быстрое тестирование матриц
- **matrix_generation/** - Генерация матриц прогнозов
- **testing/** - Тестовые файлы

## 📊 Архитектура системы

### 1. TimesFM Block
- Многомасштабные временные свертки
- Time-aware attention
- Temporal LSTM
- Специализируется на временных паттернах

### 2. TFT Block
- Temporal Fusion Transformer
- Self-attention для новостных данных
- Обработка эмбеддингов текста
- Специализируется на новостном контексте

### 3. Meta-Model
- Адаптивное взвешивание экспертов
- Две головы прогнозирования:
  - Доходность (regression)
  - Вероятность роста (classification)

## 📈 Входные и выходные данные

### Входные данные
- **Временные ряды**: OHLCV данные до дня t
- **Новости**: текстовые новости с метаданными

### Выходные данные
- `r̂t+1`: Прогноз доходности на следующий день
- `R̂t+20`: Прогноз суммарной доходности за 20 торговых дней
- `Pit ∈ [0,1]`: Вероятность роста на горизонте t+1 и t+20

## 🔧 Зависимости

### Основные библиотеки
- `torch>=2.0.0` - PyTorch для нейронных сетей
- `numpy>=1.21.0` - Численные вычисления
- `pandas>=1.3.0` - Обработка данных
- `scikit-learn>=1.0.0` - Машинное обучение
- `transformers>=4.20.0` - Hugging Face Transformers
- `sentence-transformers>=2.2.0` - Обработка текста

### Дополнительные
- `yfinance>=0.1.70` - Загрузка финансовых данных
- `streamlit` - Веб-интерфейс
- `matplotlib>=3.5.0` - Графики
- `plotly>=5.0.0` - Интерактивные графики

## 📊 Метрики оценки

### Формула итоговой оценки
```
FinalScore = 0.8 * LeaderBoard + 0.2 * Pitch
```

### Формула лидерборда
```
Score = 0.7 * MAEnorm + 0.3 * Briernorm + 0.1 * DA
```

**Компоненты:**
- **MAEnorm**: Нормализованная Mean Absolute Error (вес 0.7)
- **Briernorm**: Нормализованный Brier Score для вероятностей (вес 0.3)
- **DA**: Directional Accuracy - точность предсказания направления (вес 0.1)

## ⚡ Производительность

- **Ограничение времени**: 60 минут на полный пайплайн
- **Воспроизводимость**: Фиксированные seeds (RANDOM_SEED=42)
- **Оптимизация**: Early stopping, gradient clipping, L2 регуляризация

## 📝 Документация

- `docs/README_MVP.md` - Основная документация MVP
- `docs/USAGE_GUIDE.md` - Подробное руководство по использованию
- `docs/architecture_comparison.md` - Сравнение архитектур
- `docs/hybrid_model_explanation.md` - Объяснение гибридной модели
- `docs/TIMESFM_TFT_ANALYSIS.md` - Анализ TimesFM и TFT

## ⚠️ Важные особенности

1. **Воспроизводимость**: Фиксированные seeds (RANDOM_SEED=42)
2. **Ограничение времени**: 60 минут на полный пайплайн
3. **Оптимизация**: Early stopping, gradient clipping, L2 регуляризация
4. **Стандартный формат**: CSV выход для интеграции с системами оценки

## 🔍 Основные классы и функции

### MVPFinancialForecaster
Основной класс для обучения и прогнозирования
- `train_mode()` - Обучение модели
- `predict_mode()` - Выполнение прогнозов
- `load_artifacts()` - Загрузка сохраненных артефактов

### NewsProcessor  
Обработка новостных данных
- `extract_entities()` - Извлечение сущностей
- `calculate_sentiment()` - Анализ тональности
- `create_embeddings()` - Создание эмбеддингов

### DataLoader
Загрузка и предобработка данных
- `load_candles_data()` - Загрузка данных свечей
- `load_news_data()` - Загрузка новостей
- `load_all_raw_csv()` - Загрузка всех CSV файлов

---

*Проект реорганизован по функциональным папкам для улучшения структуры и навигации*
