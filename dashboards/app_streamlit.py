import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.main_with_timesfm_tft import MVPFinancialForecaster

st.set_page_config(page_title="MVP Forecast Dashboard", layout="wide")

st.title("MVP Financial Forecast Dashboard (TimesFM + TFT)")
st.caption("Загрузите/выберите данные → посмотрите графики → получите прогноз (одиночный или пакетный)")

# Sidebar controls
with st.sidebar:
    st.header("Параметры")
    
    # Режим работы: одиночный тикер или пакетный
    work_mode = st.radio("Режим работы", ["Одиночный тикер", "Пакетный (до 30 тикеров)"], index=0)
    
    if work_mode == "Одиночный тикер":
        symbol = st.text_input("Тикер", value="AFLT")
        symbols_list = [symbol]
    else:
        # Пакетный режим - используем базовый список по умолчанию
        st.subheader("Список тикеров")
        
        # Инициализируем session_state если его нет
        if 'symbols_input' not in st.session_state:
            st.session_state.symbols_input = "AFLT\nNVTK\nMTSS\nVTBR\nALRS"
        
        symbols_input = st.text_area(
            "Введите тикеры (по одному на строку):", 
            value=st.session_state.symbols_input,
            height=150,
            help="Максимум 30 тикеров. По одному тикеру на строку. Список будет обновлен после загрузки данных.",
            key="symbols_input"
        )
        
        symbols_list = [s.strip().upper() for s in symbols_input.split('\n') if s.strip()]
        symbols_list = symbols_list[:30]  # Ограничиваем до 30 тикеров
        
        if len(symbols_list) > 30:
            st.warning("⚠️ Выбрано более 30 тикеров. Будут обработаны только первые 30.")
            symbols_list = symbols_list[:30]
        
        st.info(f"📊 Будет обработано: {len(symbols_list)} тикеров")
        symbol = symbols_list[0] if symbols_list else "AFLT"  # Для совместимости
    
    window_size = st.number_input("Окно (дней)", min_value=10, max_value=120, value=30, step=1)
    horizons = st.multiselect("Горизонты", options=[1, 20], default=[1, 20])
    mode = st.selectbox("Режим", ["predict (артефакты)", "train+predict"])
    st.markdown("---")
    st.subheader("Источник данных")
    data_source = st.radio("Выбор", ["Загрузка CSV", "Папка data/raw"], index=0)

# Helpers
def read_csv_uploaded(file, parse_date_col=None, index_col=None):
    if not file:
        return None
    # Более робкое чтение: автоопределение разделителя
    df = pd.read_csv(file, sep=None, engine='python')
    if parse_date_col and parse_date_col in df.columns:
        df[parse_date_col] = pd.to_datetime(df[parse_date_col], errors='coerce')
        if index_col == parse_date_col:
            df = df.set_index(parse_date_col)
    return df

# Нормализация названий столбцов свечей к стандарту проекта
# приводим open/close/high/low/volume/begin/ticker → Open/Close/High/Low/Volume/Date/Symbol

def normalize_candles_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    # Карта исходных столбцов в нижнем регистре → стандартные имена
    mapping = {
        'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close',
        'volume': 'Volume', 'date': 'Date', 'begin': 'Date', 'ticker': 'Symbol'
    }
    # Создаем отображение фактического имени столбца по его lower()
    lower_to_actual = {c.lower(): c for c in df.columns}
    rename_dict = {}
    for src_lower, std_name in mapping.items():
        if src_lower in lower_to_actual:
            rename_dict[lower_to_actual[src_lower]] = std_name
    df = df.rename(columns=rename_dict)
    # Индекс по дате, если есть
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.set_index('Date').sort_index()
    return df

def load_from_data_raw():
    candles_path = os.path.join("data", "raw", "train_candles.csv")
    news_path = os.path.join("data", "raw", "train_news.csv")
    if not os.path.exists(candles_path):
        return None, None
    candles = pd.read_csv(candles_path, sep=None, engine='python')
    candles = normalize_candles_columns(candles)
    if os.path.exists(news_path):
        news = pd.read_csv(news_path, sep=None, engine='python')
        if "publish_date" in news.columns:
            news["publish_date"] = pd.to_datetime(news["publish_date"], errors='coerce')
            news = news.set_index("publish_date").sort_index()
    else:
        news = None
    return candles, news

def run_batch_predictions(symbols_list, candles_df, news_df, window_size, horizons, mode):
    """Запуск пакетного прогнозирования для списка тикеров"""
    results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Проверяем, что данные загружены
    if candles_df is None or candles_df.empty:
        st.error("❌ Данные свечей не загружены!")
        return results
    
    for i, symbol in enumerate(symbols_list):
        try:
            status_text.text(f"Обработка {symbol} ({i+1}/{len(symbols_list)})...")
            
            # Фильтруем данные по тикеру
            if "Symbol" in candles_df.columns:
                symbol_candles = candles_df[candles_df["Symbol"] == symbol].copy()
            else:
                # Если нет колонки Symbol, используем все данные
                symbol_candles = candles_df.copy()
                symbol_candles["Symbol"] = symbol
            
            # Фильтруем новости по тикеру
            if news_df is not None and not news_df.empty and "tickers" in news_df.columns:
                symbol_news = news_df[news_df["tickers"].fillna("").astype(str).str.contains(symbol, case=False, na=False)].copy()
            else:
                symbol_news = pd.DataFrame(columns=["title","publication","tickers"])
            
            if symbol_candles.empty:
                st.warning(f"⚠️ Нет данных для тикера {symbol}")
                continue
            
            # Создаем прогноз
            forecaster = MVPFinancialForecaster(symbol=symbol, window_size=int(window_size), prediction_horizons=horizons or [1, 20])
            
            if mode == "train+predict":
                _ = forecaster.train_mode(symbol_candles, symbol_news)
            
            pred = forecaster.predict_mode(symbol_candles, symbol_news)
            
            # Собираем результаты
            result = {
                'symbol': symbol,
                'r_t_plus_1': pred.get('r_t_plus_1', 0),
                'R_t_plus_20': pred.get('R_t_plus_20', 0),
                'P_t_plus_1': pred.get('P_t_plus_1', 0),
                'P_t_plus_20': pred.get('P_t_plus_20', 0)
            }
            results.append(result)
            
        except Exception as e:
            error_msg = str(e)
            if "Missing key(s) in state_dict" in error_msg:
                st.warning(f"⚠️ {symbol}: Несовместимые артефакты модели (пропуск)")
            elif "Артефакты не найдены" in error_msg:
                st.warning(f"⚠️ {symbol}: Артефакты не найдены (пропуск)")
            else:
                st.error(f"❌ {symbol}: {error_msg}")
            continue
        
        # Обновляем прогресс
        progress_bar.progress((i + 1) / len(symbols_list))
    
    status_text.text("✅ Пакетное прогнозирование завершено!")
    return results

def create_predictions_matrix(results, horizons):
    """Создание матрицы предсказаний"""
    if not results:
        return None
    
    # Создаем DataFrame с результатами
    df = pd.DataFrame(results)
    
    # Создаем матрицу для каждого горизонта
    matrices = {}
    
    for horizon in horizons:
        if horizon == 1:
            matrix_data = df[['symbol', 'r_t_plus_1', 'P_t_plus_1']].copy()
            matrix_data.columns = ['Symbol', f'Return_t+{horizon}', f'Prob_t+{horizon}']
        elif horizon == 20:
            matrix_data = df[['symbol', 'R_t_plus_20', 'P_t_plus_20']].copy()
            matrix_data.columns = ['Symbol', f'Return_t+{horizon}', f'Prob_t+{horizon}']
        
        matrices[f't+{horizon}'] = matrix_data.set_index('Symbol')
    
    return matrices

# Data input UI
col1, col2 = st.columns(2)
with col1:
    st.subheader("Временные ряды (candles)")
    candles_file = st.file_uploader("CSV: Date/Open/High/Low/Close/Volume[/Symbol]", type=["csv"], key="candles") if data_source == "Загрузка CSV" else None
with col2:
    st.subheader("Новости (news)")
    news_file = st.file_uploader("CSV: publish_date/title/publication/tickers", type=["csv"], key="news") if data_source == "Загрузка CSV" else None

if data_source == "Загрузка CSV":
    candles_df = read_csv_uploaded(candles_file, parse_date_col="Date", index_col="Date")
    # ВАЖНО: нормализуем имена столбцов и индекс
    candles_df = normalize_candles_columns(candles_df)
    news_df = read_csv_uploaded(news_file, parse_date_col="publish_date", index_col="publish_date")
else:
    candles_df, news_df = load_from_data_raw()

# Отладочная информация
if candles_df is not None and not candles_df.empty:
    st.success(f"✅ Загружены данные свечей: {len(candles_df)} записей")
    if "Symbol" in candles_df.columns:
        available_symbols = candles_df["Symbol"].unique()
        st.info(f"📊 Доступные тикеры: {', '.join(available_symbols[:10])}{'...' if len(available_symbols) > 10 else ''}")
        
        # Обновляем список тикеров для пакетного режима
        if work_mode == "Пакетный (до 30 тикеров)":
            st.subheader("🔄 Обновление списка тикеров")
            st.write("**Доступные тикеры в данных:**")
            if len(available_symbols) <= 20:
                st.write(f"{', '.join(available_symbols)}")
            else:
                st.write(f"{', '.join(available_symbols[:20])}... (всего {len(available_symbols)})")
            
            # Показываем доступные тикеры и предлагаем скопировать
            st.write("**Скопируйте тикеры выше и вставьте в поле слева:**")
            
            # Создаем кнопку для копирования
            available_tickers_text = "\n".join(available_symbols[:30])
            if st.button("📋 Скопировать доступные тикеры", help="Копирует список доступных тикеров в буфер обмена"):
                st.code(available_tickers_text, language="text")
                st.success("✅ Скопируйте тикеры выше и вставьте в поле 'Список тикеров' слева")
            
            # Показываем текущий список тикеров для справки
            st.write("**Текущий список тикеров:**")
            st.code(st.session_state.symbols_input, language="text")
else:
    st.error("❌ Данные свечей не загружены или пусты")

if news_df is not None and not news_df.empty:
    st.success(f"✅ Загружены новости: {len(news_df)} записей")
else:
    st.warning("⚠️ Новости не загружены или пусты")

# Default symbol column
if candles_df is not None and not candles_df.empty and "Symbol" not in candles_df.columns:
    candles_df = candles_df.copy()
    candles_df["Symbol"] = symbol

# Filter data by selected ticker (только для одиночного режима)
if work_mode == "Одиночный тикер":
    if candles_df is not None and not candles_df.empty and "Symbol" in candles_df.columns:
        candles_df = candles_df[candles_df["Symbol"] == symbol]

    if news_df is not None and not news_df.empty and "tickers" in news_df.columns:
        news_df = news_df[news_df["tickers"].fillna("").astype(str).str.contains(symbol, case=False, na=False)]

st.markdown("---")

# Prediction form (always rendered)
st.subheader("Предсказание")
with st.form("predict_form", clear_on_submit=False):
    run_clicked = st.form_submit_button("Запустить предсказание", type="primary")

if run_clicked:
    try:
        # Validate inputs
        if candles_df is None or candles_df.empty:
            st.error("Нужны данные временных рядов")
        else:
            required = ["Open", "High", "Low", "Close", "Volume"]
            miss = [c for c in required if c not in candles_df.columns]
            if miss:
                st.error(f"Нет колонок: {miss}")
            else:
                news_use = news_df if news_df is not None else pd.DataFrame(columns=["title","publication","tickers"]) 

                if work_mode == "Одиночный тикер":
                    # Одиночный режим (как было)
                    st.info("Процесс идёт. Подождите...")
                    forecaster = MVPFinancialForecaster(symbol=symbol, window_size=int(window_size), prediction_horizons=horizons or [1, 20])
                    if mode == "train+predict":
                        _ = forecaster.train_mode(candles_df, news_use)
                    pred = forecaster.predict_mode(candles_df, news_use)
                    st.success("Готово")
                    
                    # Results with interpretation
                    st.subheader(f"📊 Результаты прогнозирования для {symbol}")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("r̂t+1 (доходность завтра)", f"{pred.get('r_t_plus_1', 0):.4f}", 
                                 help="Прогнозируемая доходность на следующий торговый день")
                        st.metric("Pit+1 (вероятность роста завтра)", f"{pred.get('P_t_plus_1', 0):.3f}", 
                                 help="Вероятность роста цены завтра (0-1)")
                    
                    with col2:
                        st.metric("R̂t+20 (доходность за 20 дней)", f"{pred.get('R_t_plus_20', 0):.4f}", 
                                 help="Прогнозируемая суммарная доходность за 20 торговых дней")
                        st.metric("Pit+20 (вероятность роста за 20 дней)", f"{pred.get('P_t_plus_20', 0):.3f}", 
                                 help="Вероятность роста цены за 20 дней (0-1)")
                    
                    # Interpretation
                    st.subheader("🔍 Интерпретация результатов")
                    
                    r1 = pred.get('r_t_plus_1', 0)
                    r20 = pred.get('R_t_plus_20', 0)
                    p1 = pred.get('P_t_plus_1', 0)
                    p20 = pred.get('P_t_plus_20', 0)
                    
                    # Short-term interpretation
                    if r1 > 0:
                        st.success(f"📈 Краткосрочный прогноз (завтра): РОСТ на {r1*100:.2f}%")
                    else:
                        st.error(f"📉 Краткосрочный прогноз (завтра): ПАДЕНИЕ на {abs(r1)*100:.2f}%")
                    
                    if p1 > 0.6:
                        st.success(f"🎯 Высокая уверенность в росте завтра: {p1*100:.1f}%")
                    elif p1 < 0.4:
                        st.warning(f"⚠️ Низкая уверенность в росте завтра: {p1*100:.1f}%")
                    else:
                        st.info(f"⚖️ Умеренная уверенность в росте завтра: {p1*100:.1f}%")
                    
                    # Long-term interpretation
                    if r20 > 0:
                        st.success(f"📈 Долгосрочный прогноз (20 дней): РОСТ на {r20*100:.2f}%")
                    else:
                        st.error(f"📉 Долгосрочный прогноз (20 дней): ПАДЕНИЕ на {abs(r20)*100:.2f}%")
                    
                    if p20 > 0.6:
                        st.success(f"🎯 Высокая уверенность в росте за 20 дней: {p20*100:.1f}%")
                    elif p20 < 0.4:
                        st.warning(f"⚠️ Низкая уверенность в росте за 20 дней: {p20*100:.1f}%")
                    else:
                        st.info(f"⚖️ Умеренная уверенность в росте за 20 дней: {p20*100:.1f}%")
                    
                    # Trading signals
                    st.subheader("💡 Торговые сигналы")
                    if r1 > 0.01 and p1 > 0.6:
                        st.success("🟢 СИЛЬНЫЙ ПОКУПАТЕЛЬСКИЙ сигнал на завтра")
                    elif r1 < -0.01 and p1 < 0.4:
                        st.error("🔴 СИЛЬНЫЙ ПРОДАЖНЫЙ сигнал на завтра")
                    elif r1 > 0.005:
                        st.info("🟡 Слабый покупательский сигнал на завтра")
                    elif r1 < -0.005:
                        st.info("🟡 Слабый продажный сигнал на завтра")
                    else:
                        st.info("⚪ НЕЙТРАЛЬНЫЙ сигнал на завтра")
                
                else:
                    # Пакетный режим
                    st.info(f"🚀 Запуск пакетного прогнозирования для {len(symbols_list)} тикеров...")
                    
                    # Дополнительная проверка данных
                    if candles_df is None or candles_df.empty:
                        st.error("❌ Данные свечей не загружены для пакетного режима!")
                    else:
                        st.info(f"📊 Исходные данные: {len(candles_df)} записей свечей")
                        if "Symbol" in candles_df.columns:
                            available_symbols = candles_df["Symbol"].unique()
                            st.info(f"📈 Доступные тикеры в данных: {len(available_symbols)}")
                            
                            # Показываем первые 20 доступных тикеров
                            if len(available_symbols) <= 20:
                                st.write(f"**Все доступные тикеры:** {', '.join(available_symbols)}")
                            else:
                                st.write(f"**Первые 20 тикеров:** {', '.join(available_symbols[:20])}...")
                            
                            # Проверяем, какие тикеры из списка есть в данных
                            found_symbols = [s for s in symbols_list if s in available_symbols]
                            missing_symbols = [s for s in symbols_list if s not in available_symbols]
                            
                            if found_symbols:
                                st.success(f"✅ Найдены в данных ({len(found_symbols)}): {', '.join(found_symbols)}")
                            if missing_symbols:
                                st.warning(f"⚠️ Не найдены в данных ({len(missing_symbols)}): {', '.join(missing_symbols)}")
                                st.info("💡 Используйте кнопку 'Заполнить доступными' для выбора только существующих тикеров")
                        else:
                            st.warning("⚠️ В данных нет колонки 'Symbol' - будут использованы все записи для каждого тикера")
                    
                    # Запускаем пакетное прогнозирование
                    results = run_batch_predictions(symbols_list, candles_df, news_use, window_size, horizons, mode)
                    
                    if results:
                        st.success(f"✅ Обработано {len(results)} тикеров из {len(symbols_list)}")
                        
                        # Создаем матрицы предсказаний
                        matrices = create_predictions_matrix(results, horizons or [1, 20])
                        
                        if matrices:
                            st.subheader("📊 Матрица предсказаний")
                            
                            # Отображаем матрицы для каждого горизонта
                            for horizon_name, matrix in matrices.items():
                                st.subheader(f"Горизонт {horizon_name}")
                                
                                # Создаем стилизованную таблицу
                                styled_matrix = matrix.style.format({
                                    f'Return_{horizon_name}': '{:.4f}',
                                    f'Prob_{horizon_name}': '{:.3f}'
                                }).background_gradient(subset=[f'Return_{horizon_name}'], cmap='RdYlGn', vmin=-0.1, vmax=0.1)
                                
                                st.dataframe(styled_matrix, use_container_width=True)
                                
                                # Статистика по матрице
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric(f"Средняя доходность {horizon_name}", f"{matrix[f'Return_{horizon_name}'].mean():.4f}")
                                with col2:
                                    st.metric(f"Средняя вероятность {horizon_name}", f"{matrix[f'Prob_{horizon_name}'].mean():.3f}")
                                with col3:
                                    positive_count = (matrix[f'Return_{horizon_name}'] > 0).sum()
                                    st.metric(f"Положительных прогнозов {horizon_name}", f"{positive_count}/{len(matrix)}")
                            
                            # Сводная таблица всех результатов
                            st.subheader("📋 Сводная таблица результатов")
                            summary_df = pd.DataFrame(results)
                            st.dataframe(summary_df, use_container_width=True)
                            
                            # Возможность скачать результаты
                            csv = summary_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Скачать результаты CSV",
                                data=csv,
                                file_name=f"predictions_matrix_{len(symbols_list)}_tickers.csv",
                                mime="text/csv"
                            )
                        else:
                            st.error("❌ Не удалось создать матрицы предсказаний")
                    else:
                        st.error("❌ Не удалось получить результаты прогнозирования")
    except Exception as e:
        st.error(f"Ошибка предсказания: {e}")
        import traceback
        st.error(f"Детали ошибки: {traceback.format_exc()}")

st.markdown("---")

# Charts with ticker labels
try:
    if candles_df is not None and not candles_df.empty:
        st.subheader(f"📈 График цен и объемов для {symbol}")
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        ax[0].plot(candles_df.index, candles_df["Close"], label="Close", linewidth=2)
        ax[0].set_ylabel("Цена")
        ax[0].set_title(f"Цена закрытия {symbol}")
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)
        
        ax[1].bar(candles_df.index, candles_df["Volume"], color="gray", alpha=0.7)
        ax[1].set_ylabel("Объем")
        ax[1].set_title(f"Объем торгов {symbol}")
        ax[1].grid(True, alpha=0.3)
        
        st.pyplot(fig)
        
        # Data summary
        st.info(f"📊 Данные по {symbol}: {len(candles_df)} дней, период: {candles_df.index.min().strftime('%Y-%m-%d')} - {candles_df.index.max().strftime('%Y-%m-%d')}")
except Exception as e:
    st.warning(f"Не удалось отобразить график: {e}")

try:
    if news_df is not None and not news_df.empty:
        st.subheader(f"📰 Новости для {symbol}")
        st.write(f"Количество новостей: {len(news_df)}")
        show_cols = [c for c in ["title", "tickers"] if c in news_df.columns]
        if show_cols:
            st.dataframe(news_df[show_cols].head(15))
    else:
        st.info(f"📰 Новости для {symbol} не найдены")
except Exception as e:
    st.warning(f"Не удалось отобразить новости: {e}")

st.caption("UI для интерпретации: ряды, новости и предсказания TimesFM+TFT")
