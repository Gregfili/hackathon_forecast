"""
Загрузчик данных для MVP Financial Forecasting
Поддерживает структуру данных из task_1_candles.csv и task_1_news.csv
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
from typing import Tuple, Optional, Dict, Any, List

class DataLoader:
    """Класс для загрузки и предобработки данных MVP"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        self.predictions_dir = os.path.join(data_dir, "predictions")
        
        # Создаем директории если не существуют
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        os.makedirs(self.predictions_dir, exist_ok=True)
    
    def load_candles_data(self, filename: str = "task_1_candles.csv") -> pd.DataFrame:
        """
        Загрузка данных свечей
        
        Args:
            filename: Имя файла с данными свечей
            
        Returns:
            DataFrame с данными свечей
        """
        filepath = os.path.join(self.raw_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Файл не найден: {filepath}")
        
        # Загрузка с правильными названиями колонок
        df = pd.read_csv(filepath)
        
        # Стандартизация названий колонок
        column_mapping = {
            'open': 'Open',
            'close': 'Close', 
            'high': 'High',
            'low': 'Low',
            'volume': 'Volume',
            'begin': 'Date',
            'ticker': 'Symbol'
        }
        
        # Переименование колонок если необходимо
        df = df.rename(columns=column_mapping)
        
        # Обработка даты
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
        
        # Проверка необходимых колонок
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Отсутствуют необходимые колонки: {missing_columns}")
        
        # Сортировка по дате
        df = df.sort_index()
        
        print(f"✅ Загружены данные свечей: {len(df)} записей")
        print(f"   Период: {df.index.min()} - {df.index.max()}")
        print(f"   Символы: {df['Symbol'].unique() if 'Symbol' in df.columns else 'N/A'}")
        
        return df
    
    def load_news_data(self, filename: str = "task_1_news.csv") -> pd.DataFrame:
        """
        Загрузка новостных данных
        
        Args:
            filename: Имя файла с новостными данными
            
        Returns:
            DataFrame с новостными данными
        """
        filepath = os.path.join(self.raw_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Файл не найден: {filepath}")
        
        # Загрузка новостных данных
        df = pd.read_csv(filepath)
        
        # Обработка даты публикации
        if 'publish_date' in df.columns:
            df['publish_date'] = pd.to_datetime(df['publish_date'])
            df.set_index('publish_date', inplace=True)
        
        # Проверка необходимых колонок
        required_columns = ['title', 'publication', 'tickers']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Отсутствуют необходимые колонки: {missing_columns}")
        
        # Сортировка по дате
        df = df.sort_index()
        
        print(f"✅ Загружены новостные данные: {len(df)} записей")
        print(f"   Период: {df.index.min()} - {df.index.max()}")
        
        return df
    
    def load_data(self, candles_file: str = "task_1_candles.csv", 
                  news_file: str = "task_1_news.csv") -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Загрузка всех данных
        
        Args:
            candles_file: Имя файла с данными свечей
            news_file: Имя файла с новостными данными
            
        Returns:
            Tuple (candles_df, news_df)
        """
        print("📊 Загрузка данных MVP...")
        
        filepath_candles = os.path.join(self.raw_dir, candles_file)
        filepath_news = os.path.join(self.raw_dir, news_file)
        if os.path.exists(filepath_candles) and os.path.exists(filepath_news):
            candles_df = self.load_candles_data(candles_file)
            news_df = self.load_news_data(news_file)
            return candles_df, news_df
        
        # Если одиночных файлов нет — пробуем собрать из всех CSV
        print("ℹ️ Файлы по умолчанию не найдены, загружаю все CSV из data/raw...")
        return self.load_all_raw_csv()
    
    def preprocess_candles(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Предобработка данных свечей
        
        Args:
            df: DataFrame с данными свечей
            
        Returns:
            Обработанный DataFrame
        """
        df = df.copy()
        
        # Заполнение пропусков
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # Удаление дубликатов
        df = df.drop_duplicates()
        
        # Фильтрация аномальных значений
        for col in ['Open', 'High', 'Low', 'Close']:
            df = df[df[col] > 0]  # Цены должны быть положительными
        
        # Проверка логической корректности OHLC
        df = df[(df['High'] >= df['Low']) & 
                (df['High'] >= df['Open']) & 
                (df['High'] >= df['Close']) &
                (df['Low'] <= df['Open']) & 
                (df['Low'] <= df['Close'])]
        
        print(f"✅ Предобработка свечей завершена: {len(df)} записей")
        
        return df
    
    def preprocess_news(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Предобработка новостных данных
        
        Args:
            df: DataFrame с новостными данными
            
        Returns:
            Обработанный DataFrame
        """
        df = df.copy()
        
        # Удаление пустых записей
        df = df.dropna(subset=['title', 'publication'])
        
        # Очистка текста
        df['title'] = df['title'].str.strip()
        df['publication'] = df['publication'].str.strip()
        
        # Удаление дубликатов
        df = df.drop_duplicates(subset=['title'])
        
        # Обработка тикеров
        if 'tickers' in df.columns:
            # Разделение тикеров если они в одной строке
            df['tickers_list'] = df['tickers'].str.split(',').str.strip()
        
        print(f"✅ Предобработка новостей завершена: {len(df)} записей")
        
        return df
    
    def save_processed_data(self, candles_df: pd.DataFrame, news_df: pd.DataFrame):
        """
        Сохранение обработанных данных
        
        Args:
            candles_df: Обработанные данные свечей
            news_df: Обработанные новостные данные
        """
        candles_path = os.path.join(self.processed_dir, "processed_candles.csv")
        news_path = os.path.join(self.processed_dir, "processed_news.csv")
        
        candles_df.to_csv(candles_path)
        news_df.to_csv(news_path)
        
        print(f"💾 Обработанные данные сохранены:")
        print(f"   Свечи: {candles_path}")
        print(f"   Новости: {news_path}")
    
    def load_processed_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Загрузка предобработанных данных
        
        Returns:
            Tuple (candles_df, news_df)
        """
        candles_path = os.path.join(self.processed_dir, "processed_candles.csv")
        news_path = os.path.join(self.processed_dir, "processed_news.csv")
        
        if not os.path.exists(candles_path) or not os.path.exists(news_path):
            raise FileNotFoundError("Предобработанные данные не найдены. Выполните предобработку сначала.")
        
        candles_df = pd.read_csv(candles_path, index_col=0, parse_dates=True)
        news_df = pd.read_csv(news_path, index_col=0, parse_dates=True)
        
        print("✅ Предобработанные данные загружены")
        
        return candles_df, news_df

    def load_all_raw_csv(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Загружает и объединяет все CSV из data/raw по типам (свечи и новости)."""
        candle_like_cols = {"open", "close", "high", "low", "volume", "begin", "ticker"}
        news_like_cols = {"publish_date", "title", "publication", "tickers"}
        
        candle_frames: List[pd.DataFrame] = []
        news_frames: List[pd.DataFrame] = []
        
        for fname in os.listdir(self.raw_dir):
            if not fname.lower().endswith(".csv"):
                continue
            fpath = os.path.join(self.raw_dir, fname)
            try:
                df = pd.read_csv(fpath)
            except Exception:
                continue
            cols_lower = set(c.lower() for c in df.columns)
            if candle_like_cols.issubset(cols_lower):
                candle_frames.append(df)
            elif news_like_cols.issubset(cols_lower):
                news_frames.append(df)
        
        candles_df = pd.concat(candle_frames, ignore_index=True) if candle_frames else pd.DataFrame()
        news_df = pd.concat(news_frames, ignore_index=True) if news_frames else pd.DataFrame()
        
        if not candles_df.empty:
            candles_df = self.load_candles_dataframe(candles_df)
        if not news_df.empty:
            news_df = self.load_news_dataframe(news_df)
        
        return candles_df, news_df

    def load_competition_splits(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Загружает competition-сплиты, если они есть в data/raw.
        Возвращает: (train_candles, train_news, public_test_candles, private_test_candles, test_news)
        Бросает FileNotFoundError, если какой-то из файлов не найден.
        Ожидаемые имена файлов:
          - train_candles.csv, train_news.csv
          - public_test_candles.csv, private_test_candles.csv
          - test_news.csv
        """
        raw = self.raw_dir
        files = {
            'train_candles': os.path.join(raw, 'train_candles.csv'),
            'train_news': os.path.join(raw, 'train_news.csv'),
            'public_test_candles': os.path.join(raw, 'public_test_candles.csv'),
            'private_test_candles': os.path.join(raw, 'private_test_candles.csv'),
            'test_news': os.path.join(raw, 'test_news.csv'),
        }
        for k, p in files.items():
            if not os.path.exists(p):
                raise FileNotFoundError(f"Не найден файл сплита {k}: {p}")
        
        # Используем уже написанные нормализаторы датафреймов
        train_candles = self.load_candles_dataframe(pd.read_csv(files['train_candles']))
        public_test_candles = self.load_candles_dataframe(pd.read_csv(files['public_test_candles']))
        private_test_candles = self.load_candles_dataframe(pd.read_csv(files['private_test_candles']))
        
        train_news = self.load_news_dataframe(pd.read_csv(files['train_news']))
        test_news = self.load_news_dataframe(pd.read_csv(files['test_news']))
        
        return train_candles, train_news, public_test_candles, private_test_candles, test_news

    def load_candles_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Приводит произвольно загруженный DataFrame свечей к стандартному виду."""
        column_mapping = {
            'open': 'Open',
            'close': 'Close', 
            'high': 'High',
            'low': 'Low',
            'volume': 'Volume',
            'begin': 'Date',
            'ticker': 'Symbol'
        }
        df = df.rename(columns={k: v for k, v in column_mapping.items() if k in map(str.lower, df.columns)})
        # На случай если регистр разный — дублируем переименование в нижнем регистре
        lower_map = {c.lower(): c for c in df.columns}
        for k, v in column_mapping.items():
            if k in lower_map and v not in df.columns:
                df[v] = df[lower_map[k]]
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date')
            df = df.set_index('Date')
        return df

    def load_news_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Приводит произвольно загруженный DataFrame новостей к стандартному виду."""
        column_mapping = {
            'publish_date': 'publish_date',
            'title': 'title',
            'publication': 'publication',
            'tickers': 'tickers'
        }
        # Привести к нижнему регистру для поиска
        lower_map = {c.lower(): c for c in df.columns}
        for k, v in column_mapping.items():
            if k in lower_map and v not in df.columns:
                df[v] = df[lower_map[k]]
        if 'publish_date' in df.columns:
            df['publish_date'] = pd.to_datetime(df['publish_date'])
            df = df.sort_values('publish_date')
            df = df.set_index('publish_date')
        return df
    
    def load_new_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Загружает новые данные из data/new_data/"""
        new_data_dir = os.path.join(self.data_dir, "new_data")
        
        if not os.path.exists(new_data_dir):
            raise FileNotFoundError(f"Директория с новыми данными не найдена: {new_data_dir}")
        
        # Загрузка новых данных свечей
        candles_files = [f for f in os.listdir(new_data_dir) if f.startswith('candles') and f.endswith('.csv')]
        if not candles_files:
            raise FileNotFoundError(f"Файлы с новыми данными свечей не найдены в {new_data_dir}")
        
        candles_df = pd.concat([
            pd.read_csv(os.path.join(new_data_dir, f)) for f in candles_files
        ], ignore_index=True)
        
        # Загрузка новых новостных данных
        news_files = [f for f in os.listdir(new_data_dir) if f.startswith('news') and f.endswith('.csv')]
        if not news_files:
            raise FileNotFoundError(f"Файлы с новыми новостными данными не найдены в {new_data_dir}")
        
        news_df = pd.concat([
            pd.read_csv(os.path.join(new_data_dir, f)) for f in news_files
        ], ignore_index=True)
        
        # Нормализация данных
        candles_df = self.load_candles_dataframe(candles_df)
        news_df = self.load_news_dataframe(news_df)
        
        print(f"✅ Загружены новые данные:")
        print(f"   Свечи: {len(candles_df)} записей, период: {candles_df.index.min()} - {candles_df.index.max()}")
        print(f"   Новости: {len(news_df)} записей, период: {news_df.index.min()} - {news_df.index.max()}")
        
        return candles_df, news_df
    
    def split_data_by_date(self, candles_df: pd.DataFrame, news_df: pd.DataFrame, 
                          split_date: str = "2024-09-08") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Разделяет данные по дате для обучения и тестирования
        
        Args:
            candles_df: DataFrame с данными свечей
            news_df: DataFrame с новостными данными
            split_date: Дата разделения (по умолчанию 8 сентября 2024)
            
        Returns:
            Tuple (train_candles, test_candles, train_news, test_news)
        """
        split_dt = datetime.strptime(split_date, "%Y-%m-%d")
        
        # Разделение данных свечей
        train_candles = candles_df[candles_df.index < split_dt].copy()
        test_candles = candles_df[candles_df.index >= split_dt].copy()
        
        # Разделение новостных данных
        train_news = news_df[news_df.index < split_dt].copy()
        test_news = news_df[news_df.index >= split_dt].copy()
        
        print(f"📅 Разделение данных по дате {split_date}:")
        print(f"   Обучающие данные:")
        print(f"     Свечи: {len(train_candles)} записей, период: {train_candles.index.min()} - {train_candles.index.max()}")
        print(f"     Новости: {len(train_news)} записей, период: {train_news.index.min()} - {train_news.index.max()}")
        print(f"   Тестовые данные:")
        print(f"     Свечи: {len(test_candles)} записей, период: {test_candles.index.min()} - {test_candles.index.max()}")
        print(f"     Новости: {len(test_news)} записей, период: {test_news.index.min()} - {test_news.index.max()}")
        
        return train_candles, test_candles, train_news, test_news

def main():
    """Пример использования DataLoader"""
    loader = DataLoader()
    
    try:
        # Загрузка данных
        candles_df, news_df = loader.load_data()
        
        # Предобработка
        candles_processed = loader.preprocess_candles(candles_df)
        news_processed = loader.preprocess_news(news_df)
        
        # Сохранение обработанных данных
        loader.save_processed_data(candles_processed, news_processed)
        
        print("\n📊 Статистика данных:")
        print(f"Свечи: {candles_processed.shape}")
        print(f"Новости: {news_processed.shape}")
        
    except FileNotFoundError as e:
        print(f"❌ Ошибка: {e}")
        print("Разместите файлы task_1_candles.csv и task_1_news.csv в папке data/raw/")

if __name__ == "__main__":
    main()
