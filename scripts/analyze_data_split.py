#!/usr/bin/env python3
"""
Анализ разделения данных по дате 8 сентября 2024
"""

import pandas as pd
from datetime import datetime

def analyze_data_split():
    # Загружаем данные свечей
    df = pd.read_csv('data/new_data/candles.csv')
    df['begin'] = pd.to_datetime(df['begin'])
    
    # Разделяем по дате 8 сентября 2024
    split_date = datetime(2024, 9, 8)
    train_data = df[df['begin'] < split_date]
    test_data = df[df['begin'] >= split_date]
    
    print("=== АНАЛИЗ ДАННЫХ СВЕЧЕЙ ===")
    print(f"Общее количество записей: {len(df)}")
    print(f"Период данных: {df['begin'].min()} - {df['begin'].max()}")
    print()
    print(f"Данные ДО 8 сентября 2024:")
    print(f"  Количество записей: {len(train_data)}")
    print(f"  Период: {train_data['begin'].min()} - {train_data['begin'].max()}")
    print(f"  Тикеры: {sorted(train_data['ticker'].unique())}")
    print()
    print(f"Данные ПОСЛЕ 8 сентября 2024 (только для теста):")
    print(f"  Количество записей: {len(test_data)}")
    print(f"  Период: {test_data['begin'].min()} - {test_data['begin'].max()}")
    print(f"  Тикеры: {sorted(test_data['ticker'].unique())}")
    
    # Анализ новостей
    print("\n=== АНАЛИЗ НОВОСТНЫХ ДАННЫХ ===")
    news_df = pd.read_csv('data/new_data/news.csv')
    news_df['publish_date'] = pd.to_datetime(news_df['publish_date'])
    
    train_news = news_df[news_df['publish_date'] < split_date]
    test_news = news_df[news_df['publish_date'] >= split_date]
    
    print(f"Общее количество новостей: {len(news_df)}")
    print(f"Период новостей: {news_df['publish_date'].min()} - {news_df['publish_date'].max()}")
    print()
    print(f"Новости ДО 8 сентября 2024:")
    print(f"  Количество: {len(train_news)}")
    print(f"  Период: {train_news['publish_date'].min()} - {train_news['publish_date'].max()}")
    print()
    print(f"Новости ПОСЛЕ 8 сентября 2024 (только для теста):")
    print(f"  Количество: {len(test_news)}")
    print(f"  Период: {test_news['publish_date'].min()} - {test_news['publish_date'].max()}")

if __name__ == "__main__":
    analyze_data_split()
