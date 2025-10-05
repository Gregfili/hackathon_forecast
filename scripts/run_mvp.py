"""
Batch runner for MVP: loads data/raw CSVs, trains per ticker, predicts, saves combined CSV.
Adds competition mode: train on train_*; predict on public/private test with test_news.
"""

import os
import sys
import time
import argparse
import pandas as pd
from typing import List

from core.data_loader import DataLoader
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.main_with_timesfm_tft import MVPFinancialForecaster


def run_for_all_tickers(data_dir: str = "data") -> pd.DataFrame:
    print("Процесс идёт. Подождите...", flush=True)
    loader = DataLoader(data_dir)
    candles_df, news_df = loader.load_all_raw_csv()

    if candles_df.empty:
        raise RuntimeError("Не найдены данные свечей в data/raw")

    tickers = sorted(candles_df['Symbol'].dropna().unique()) if 'Symbol' in candles_df.columns else ["AAPL"]

    results = []

    for symbol in tickers:
        try:
            print(f"\n===== Processing {symbol} =====", flush=True)
            symbol_candles = candles_df[candles_df['Symbol'] == symbol] if 'Symbol' in candles_df.columns else candles_df

            # Генерация новостей: фильтруем по тикеру, если указаны
            if not news_df.empty and 'tickers' in news_df.columns:
                mask = news_df['tickers'].fillna('').astype(str).str.contains(symbol)
                symbol_news = news_df[mask].copy()
            else:
                symbol_news = news_df.copy()

            forecaster = MVPFinancialForecaster(symbol=symbol)
            _ = forecaster.train_mode(symbol_candles, symbol_news)
            pred = forecaster.predict_mode(symbol_candles, symbol_news)
            results.append(pred)
        except Exception as e:
            print(f"❌ Ошибка для {symbol}: {e}", flush=True)
            continue

    df = pd.DataFrame(results)
    out_dir = os.path.join(data_dir, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "mvp_predictions_batch.csv")
    df.to_csv(out_path, index=False)
    print(f"\n📄 Сводный файл прогнозов: {out_path}", flush=True)
    return df


def run_competition(data_dir: str = "data") -> None:
    print("Режим соревнования. Обучение: train_* → Предсказания: public/private_test c test_news", flush=True)
    loader = DataLoader(data_dir)

    # Загрузка сплитов
    train_candles, train_news, public_test_candles, private_test_candles, test_news = loader.load_competition_splits()

    # Тикеры берем из train_candles
    tickers = sorted(train_candles['Symbol'].dropna().unique()) if 'Symbol' in train_candles.columns else ["AAPL"]

    out_dir = os.path.join(data_dir, "predictions")
    os.makedirs(out_dir, exist_ok=True)

    public_rows = []
    private_rows = []

    for symbol in tickers:
        print(f"\n===== Competition: {symbol} =====", flush=True)

        symbol_train = train_candles[train_candles['Symbol'] == symbol] if 'Symbol' in train_candles.columns else train_candles
        # Новости: используем train_news для тренировки, test_news для обоих тестов
        train_news_symbol = train_news[train_news['tickers'].fillna('').astype(str).str.contains(symbol)] if 'tickers' in train_news.columns else train_news
        test_news_symbol = test_news[test_news['tickers'].fillna('').astype(str).str.contains(symbol)] if 'tickers' in test_news.columns else test_news

        # Обучение на train
        forecaster = MVPFinancialForecaster(symbol=symbol)
        try:
            _ = forecaster.train_mode(symbol_train, train_news_symbol)
        except Exception as e:
            print(f"❌ Пропуск {symbol} (train failed): {e}")
            continue

        # Предсказание на public_test
        symbol_public = public_test_candles[public_test_candles['Symbol'] == symbol] if 'Symbol' in public_test_candles.columns else public_test_candles
        try:
            pub_pred = forecaster.predict_mode(symbol_public, test_news_symbol)
            pub_pred['set'] = 'public'
            public_rows.append(pub_pred)
        except Exception as e:
            print(f"❌ Ошибка public_test для {symbol}: {e}")

        # Предсказание на private_test
        symbol_private = private_test_candles[private_test_candles['Symbol'] == symbol] if 'Symbol' in private_test_candles.columns else private_test_candles
        try:
            prv_pred = forecaster.predict_mode(symbol_private, test_news_symbol)
            prv_pred['set'] = 'private'
            private_rows.append(prv_pred)
        except Exception as e:
            print(f"❌ Ошибка private_test для {symbol}: {e}")

    if public_rows:
        pd.DataFrame(public_rows).to_csv(os.path.join(out_dir, 'public_predictions.csv'), index=False)
        print(f"📄 public_predictions.csv готов", flush=True)
    if private_rows:
        pd.DataFrame(private_rows).to_csv(os.path.join(out_dir, 'private_predictions.csv'), index=False)
        print(f"📄 private_predictions.csv готов", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['batch', 'competition'], default='batch')
    args = parser.parse_args()

    print("Запуск пакетного процесса прогнозирования...", flush=True)
    if args.mode == 'competition':
        run_competition()
    else:
        run_for_all_tickers()


if __name__ == "__main__":
    main()
