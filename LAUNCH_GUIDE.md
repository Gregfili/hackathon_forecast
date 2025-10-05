# 🚀 Руководство по запуску проекта

## 📋 Содержание
1. [Подготовка окружения](#подготовка-окружения)
2. [Запуск через терминал](#запуск-через-терминал)
3. [Запуск через Streamlit дашборд](#запуск-через-streamlit-дашборд)
4. [Пакетный режим](#пакетный-режим)
5. [Тестирование](#тестирование)
6. [Устранение неполадок](#устранение-неполадок)

---

## 🔧 Подготовка окружения

### 1. Активация виртуальной среды
```bash
# Windows
.\venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Установка зависимостей
```bash
pip install -r config/requirements.txt
```

### 3. Проверка установки
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import streamlit; print('Streamlit установлен')"
```

---

## 💻 Запуск через терминал

### 1. Одиночный тикер - Обучение и прогнозирование
```bash
# Обучение модели для тикера AFLT
python core/main_with_timesfm_tft.py --symbol AFLT --mode train

# Прогнозирование для тикера AFLT
python core/main_with_timesfm_tft.py --symbol AFLT --mode predict
```

### 2. Пакетный режим - Все тикеры
```bash
# Запуск для всех тикеров из данных
python scripts/run_mvp.py
```

### 3. Генерация матриц прогнозов
```bash
# Простая матрица (19 тикеров × 20 дней)
python scripts/matrix_generation/simple_matrix_generator.py

# Реальная матрица с полными данными
python scripts/matrix_generation/generate_real_matrix.py
```

### 4. Тестирование компонентов
```bash
# Тест основной модели
python scripts/testing/test_timesfm_tft.py

# Тест генерации матриц
python scripts/testing/test_matrix_generation.py

# Тест продолжения обучения
python scripts/testing/test_continue_training.py
```

---

## 🌐 Запуск через Streamlit дашборд

### 1. Основной дашборд
```bash
streamlit run dashboards/app_streamlit.py
```
**URL:** http://localhost:8501

**Возможности:**
- ✅ Одиночный тикер (AFLT по умолчанию)
- ✅ Пакетный режим (до 30 тикеров)
- ✅ Загрузка данных через интерфейс
- ✅ Автоматическое заполнение доступными тикерами
- ✅ Матрица прогнозов 19×20 дней
- ✅ Учет выходных дней (нулевые значения)

### 2. Дашборд матричных прогнозов
```bash
streamlit run dashboards/matrix_forecast_dashboard.py
```

### 3. Финальный дашборд
```bash
streamlit run dashboards/final_matrix_dashboard.py
```

---

## 📊 Пакетный режим

### 1. Полный пайплайн для всех тикеров
```bash
python scripts/run_mvp.py --mode batch
```

### 2. Быстрое тестирование матриц
```bash
python scripts/quick_matrix_test.py
```

### 3. Переобучение с новыми данными
```bash
python models/retrain_with_new_data.py
```

### 4. Продолжение обучения
```bash
python models/continue_training.py
```

---

## 🧪 Тестирование

### 1. Тест загрузки данных
```bash
python scripts/testing/test_data_loading.py
```

### 2. Тест обновленных моделей
```bash
python scripts/testing/test_updated_models.py
```

### 3. Анализ разделения данных
```bash
python scripts/analyze_data_split.py
```

---

## 📁 Структура выходных файлов

### Результаты прогнозирования
```
data/predictions/
├── simple_matrix_predictions.csv    # Матрица 19×20 (основной результат)
├── real_matrix_predictions.csv      # Полная матрица с метаданными
├── mvp_predictions_batch.csv        # Пакетные прогнозы
└── demo_matrix_predictions.csv      # Демо матрица
```

### Артефакты моделей
```
artifacts/
├── AFLT_artifacts.pkl              # Модель для AFLT
├── ALRS_artifacts.pkl              # Модель для ALRS
├── CHMF_artifacts.pkl              # Модель для CHMF
└── ...                             # Остальные тикеры
```

---

## ⚙️ Параметры запуска

### Основные параметры
- `--symbol` - Тикер для обработки (по умолчанию: AFLT)
- `--mode` - Режим работы (train/predict)
- `--window_size` - Размер окна (по умолчанию: 30)
- `--horizons` - Горизонты прогнозирования (по умолчанию: [1, 20])

### Примеры команд
```bash
# Обучение с кастомными параметрами
python core/main_with_timesfm_tft.py --symbol SBER --mode train --window_size 60

# Прогнозирование с разными горизонтами
python core/main_with_timesfm_tft.py --symbol GAZP --mode predict --horizons 1,5,10,20
```

---

## 🚨 Устранение неполадок

### 1. Ошибка "No module named streamlit"
```bash
# Активируйте виртуальную среду
.\venv\Scripts\activate

# Переустановите зависимости
pip install -r config/requirements.txt
```

### 2. Ошибка "ModuleNotFoundError"
```bash
# Убедитесь, что вы в корневой папке проекта
cd D:\Projects\hackathon_forecast1

# Проверьте структуру папок
ls core/ dashboards/ scripts/
```

### 3. Ошибка загрузки артефактов
```bash
# Удалите старые артефакты и переобучите
rm -rf artifacts/
python core/main_with_timesfm_tft.py --symbol AFLT --mode train
```

### 4. Проблемы с данными
```bash
# Проверьте наличие данных
ls data/raw/
ls data/new_data/

# Запустите тест загрузки данных
python scripts/testing/test_data_loading.py
```

---

## 📈 Мониторинг производительности

### 1. Логи выполнения
```bash
# Запуск с подробными логами
python core/main_with_timesfm_tft.py --symbol AFLT --mode train --verbose

# Пакетный режим с прогресс-баром
python scripts/run_mvp.py --progress
```

### 2. Проверка результатов
```bash
# Просмотр матрицы прогнозов
head -5 data/predictions/simple_matrix_predictions.csv

# Проверка артефактов
ls -la artifacts/
```

---

## 🎯 Рекомендуемый workflow

### Для разработки:
1. `streamlit run dashboards/app_streamlit.py` - Интерактивная разработка
2. Тестирование через веб-интерфейс
3. Анализ результатов в браузере

### Для продакшена:
1. `python scripts/run_mvp.py` - Пакетная обработка
2. `python scripts/matrix_generation/simple_matrix_generator.py` - Генерация матриц
3. Проверка файлов в `data/predictions/`

### Для отладки:
1. `python scripts/testing/test_timesfm_tft.py` - Тест модели
2. `python scripts/analyze_data_split.py` - Анализ данных
3. Проверка логов в консоли

---

## 📞 Поддержка

При возникновении проблем:
1. Проверьте активацию виртуальной среды
2. Убедитесь в наличии всех зависимостей
3. Проверьте структуру папок проекта
4. Запустите тестовые скрипты для диагностики

**Удачного прогнозирования! 🚀**
