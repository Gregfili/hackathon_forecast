"""
Financial forecasting MVP with TimesFM and TFT components
Implements train/predict modes with returns forecasting (t+1, t+20) and growth probability
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sentence_transformers import SentenceTransformer
import yfinance as yf
import requests
import json
from datetime import datetime, timedelta
import warnings
import argparse
import os
import pickle
import time
import random
from typing import Dict, List, Tuple, Optional

# Set seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)

warnings.filterwarnings('ignore')

class NewsProcessor:
    """Класс для обработки новостных данных"""
    
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.sentiment_keywords = {
            'positive': ['рост', 'увеличение', 'прибыль', 'успех', 'достижение', 'рост', 'повышение'],
            'negative': ['падение', 'снижение', 'убыток', 'кризис', 'проблема', 'риск', 'снижение'],
            'neutral': ['стабильность', 'поддержание', 'сохранение', 'уровень']
        }
    
    def extract_entities(self, text):
        """Извлечение ключевых финансовых сущностей"""
        financial_terms = ['акция', 'облигация', 'валюта', 'нефть', 'золото', 'биткоин', 'рынок', 'индекс']
        entities = []
        text_lower = text.lower()
        for term in financial_terms:
            if term in text_lower:
                entities.append(term)
        return entities
    
    def analyze_sentiment(self, text):
        """Простой анализ тональности на основе ключевых слов"""
        text_lower = text.lower()
        positive_count = sum(1 for word in self.sentiment_keywords['positive'] if word in text_lower)
        negative_count = sum(1 for word in self.sentiment_keywords['negative'] if word in text_lower)
        neutral_count = sum(1 for word in self.sentiment_keywords['neutral'] if word in text_lower)
        
        total = positive_count + negative_count + neutral_count
        if total == 0:
            return 0.5  # нейтральная тональность
        
        return (positive_count + 0.5 * neutral_count) / total
    
    def get_text_embeddings(self, texts):
        """Получение эмбеддингов для текстов"""
        if not texts:
            return np.zeros((1, 384))  # Размер эмбеддинга для all-MiniLM-L6-v2
        embeddings = self.model.encode(texts)
        return embeddings
    
    def prepare_news_features(self, news_df, use_embeddings=True):
        """Подготовка признаков из новостей с эмбеддингами (устойчиво к отсутствующим колонкам)"""
        if news_df is None or len(news_df) == 0:
            return np.zeros(389 if use_embeddings else 5)
        df = news_df.copy()
        # Обеспечиваем наличие необходимых колонок
        if 'title' not in df.columns:
            if 'publication' in df.columns:
                df['title'] = df['publication'].astype(str)
            else:
                df['title'] = ""
        if 'sentiment' not in df.columns:
            # Оценка простого sentiment по заголовку
            try:
                df['sentiment'] = df['title'].astype(str).apply(self.analyze_sentiment)
            except Exception:
                df['sentiment'] = 0.5
        if 'relevance' not in df.columns:
            df['relevance'] = 1.0
        
        sentiments = df['sentiment'].astype(float).values
        relevances = df['relevance'].astype(float).values
        
        statistical_features = np.array([
            np.mean(sentiments) if len(sentiments) else 0.0,
            np.std(sentiments) if len(sentiments) > 1 else 0.0,
            np.mean(relevances) if len(relevances) else 0.0,
            np.std(relevances) if len(relevances) > 1 else 0.0,
            len(df)
        ])
        
        if not use_embeddings:
            return statistical_features
        
        texts = df['title'].astype(str).tolist()[:10]
        if texts:
            try:
                text_embeddings = self.get_text_embeddings(texts)
                avg_embedding = np.mean(text_embeddings, axis=0)
                embedding_mean = np.mean(avg_embedding)
                embedding_std = np.std(avg_embedding)
                if embedding_std > 1e-8:
                    avg_embedding = (avg_embedding - embedding_mean) / embedding_std
                else:
                    avg_embedding = np.zeros(384)
            except Exception:
                avg_embedding = np.zeros(384)
        else:
            avg_embedding = np.zeros(384)
        
        combined_features = np.concatenate([statistical_features, avg_embedding])
        return combined_features


class TimeSeriesProcessor:
    """Класс для обработки временных рядов с поддержкой MVP горизонтов"""
    
    def __init__(self, window_size=30, prediction_horizons=[1, 20], full_horizon_days=21):
        self.window_size = window_size
        self.prediction_horizons = prediction_horizons  # [t+1, t+20] для MVP
        self.full_horizon_days = full_horizon_days  # 21 день (t+0 до t+20)
        self.scaler = MinMaxScaler()
        self.feature_scaler = StandardScaler()
        self.target_scalers = {h: StandardScaler() for h in prediction_horizons}
        # Дополнительные скейлеры для полного горизонта
        self.full_horizon_scalers = {d: StandardScaler() for d in range(full_horizon_days)}
    
    def prepare_features(self, df):
        """Подготовка технических индикаторов"""
        df = df.copy()
        
        # Базовые цены
        df['high_low_ratio'] = df['High'] / df['Low']
        df['open_close_ratio'] = df['Open'] / df['Close']
        
        # Скользящие средние
        df['sma_5'] = df['Close'].rolling(window=5).mean()
        df['sma_10'] = df['Close'].rolling(window=10).mean()
        df['sma_20'] = df['Close'].rolling(window=20).mean()
        
        # Экспоненциальные скользящие средние
        df['ema_5'] = df['Close'].ewm(span=5).mean()
        df['ema_10'] = df['Close'].ewm(span=10).mean()
        
        # Волатильность
        df['volatility_5'] = df['Close'].rolling(window=5).std()
        df['volatility_10'] = df['Close'].rolling(window=10).std()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12).mean()
        exp2 = df['Close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        
        # Bollinger Bands
        df['bb_middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        return df
    
    def create_sequences(self, data, features, target_col='Close'):
        """Создание последовательностей для обучения с множественными горизонтами"""
        X, y_dict = [], {h: [] for h in self.prediction_horizons}
        
        max_horizon = max(self.prediction_horizons)
        total_len = len(data)
        
        # Диапазон: последний индекс i таков, что i + max_horizon <= total_len - 1
        # => i <= total_len - max_horizon - 1. Верхняя граница range эксклюзивная, используем (total_len - max_horizon)
        for i in range(self.window_size, max(self.window_size, total_len - max_horizon)):
            # Входные данные
            seq = data[features].iloc[i-self.window_size:i].values
            X.append(seq)
            
            # Целевые значения для каждого горизонта
            current_price = data[target_col].iloc[i]
            
            for horizon in self.prediction_horizons:
                target_idx = i + horizon
                if target_idx >= total_len:
                    continue  # безопасность
                if horizon == 1:
                    next_price = data[target_col].iloc[target_idx]
                    return_val = (next_price - current_price) / current_price
                else:
                    future_price = data[target_col].iloc[target_idx]
                    return_val = (future_price - current_price) / current_price
                
                y_dict[horizon].append(return_val)
        
        # Нормализация целевых значений для каждого горизонта
        y_normalized = {}
        for horizon in self.prediction_horizons:
            vals = np.array(y_dict[horizon])
            if vals.size == 0:
                y_normalized[horizon] = vals
            else:
                y_normalized[horizon] = self.normalize_target(vals, horizon, fit=True)
        
        return np.array(X), y_normalized
    
    def create_full_horizon_sequences(self, data, features, target_col='Close'):
        """Создание последовательностей для полного горизонта (t+0 до t+20)"""
        X, y_dict = [], {d: [] for d in range(self.full_horizon_days)}
        
        total_len = len(data)
        
        for i in range(self.window_size, total_len - self.full_horizon_days + 1):
            # Входные данные
            seq = data[features].iloc[i-self.window_size:i].values
            X.append(seq)
            
            # Целевые значения для каждого дня от t+0 до t+20
            current_price = data[target_col].iloc[i]
            
            for day in range(self.full_horizon_days):
                target_idx = i + day
                if target_idx >= total_len:
                    continue
                
                future_price = data[target_col].iloc[target_idx]
                return_val = (future_price - current_price) / current_price
                y_dict[day].append(return_val)
        
        # Нормализация целевых значений для каждого дня
        y_normalized = {}
        for day in range(self.full_horizon_days):
            vals = np.array(y_dict[day])
            if vals.size == 0:
                y_normalized[day] = vals
            else:
                y_normalized[day] = self.normalize_full_horizon_target(vals, day, fit=True)
        
        return np.array(X), y_normalized
    
    def normalize_full_horizon_target(self, y, day, fit=False):
        """Нормализация целевых значений для конкретного дня"""
        if fit:
            return self.full_horizon_scalers[day].fit_transform(y.reshape(-1, 1))[:, 0]
        return self.full_horizon_scalers[day].transform(y.reshape(-1, 1))[:, 0]
    
    def denormalize_full_horizon_predictions(self, y, day):
        """Денормализация прогнозов для конкретного дня"""
        y_array = np.array(y).reshape(-1, 1)
        return self.full_horizon_scalers[day].inverse_transform(y_array)[:, 0]
    
    def normalize_data(self, data, fit=False):
        """Нормализация данных"""
        if fit:
            return self.scaler.fit_transform(data)
        return self.scaler.transform(data)
    
    def normalize_target(self, y, horizon, fit=False):
        """Нормализация целевых значений для конкретного горизонта"""
        if fit:
            return self.target_scalers[horizon].fit_transform(y.reshape(-1, 1))[:, 0]
        return self.target_scalers[horizon].transform(y.reshape(-1, 1))[:, 0]
    
    def denormalize_predictions(self, y, horizon):
        """Денормализация прогнозов для конкретного горизонта"""
        y_array = np.array(y).reshape(-1, 1)
        return self.target_scalers[horizon].inverse_transform(y_array)[:, 0]

class TimesFMBlock(nn.Module):
    """
    TimesFM Block - специализированный блок для временных рядов
    Основан на архитектуре TimesFM от Google
    """
    
    def __init__(self, input_dim, hidden_dim=128, num_scales=3):
        super(TimesFMBlock, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        
        # Убеждаемся, что hidden_dim делится на num_scales
        scale_dim = hidden_dim // num_scales
        remainder = hidden_dim % num_scales
        
        # Multi-scale temporal convolutions
        self.temporal_convs = nn.ModuleList([
            nn.Conv1d(input_dim, scale_dim + (1 if i < remainder else 0), kernel_size=2**i+1, padding=2**i//2)
            for i in range(num_scales)
        ])
        
        # Time-aware attention
        self.time_attention = nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=0.1)
        
        # Temporal feature extraction
        self.temporal_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, num_layers=2, dropout=0.2)
        
        # Normalization layers
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(scale_dim + (1 if i < remainder else 0)) for i in range(num_scales)
        ])
        
        self.final_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        """
        batch_size, seq_len, _ = x.shape
        
        # Multi-scale temporal convolutions
        x_conv = x.transpose(1, 2)  # [batch_size, input_dim, seq_len]
        
        scale_outputs = []
        for i, conv in enumerate(self.temporal_convs):
            scale_out = conv(x_conv)  # [batch_size, hidden_dim//num_scales, seq_len]
            scale_out = scale_out.transpose(1, 2)  # [batch_size, seq_len, hidden_dim//num_scales]
            scale_out = self.layer_norms[i](scale_out)
            scale_out = F.relu(scale_out)
            # Убеждаемся, что все выходы имеют одинаковую длину последовательности
            if i > 0 and scale_out.shape[1] != scale_outputs[0].shape[1]:
                scale_out = F.interpolate(scale_out.transpose(1, 2), size=scale_outputs[0].shape[1], mode='linear', align_corners=False).transpose(1, 2)
            scale_outputs.append(scale_out)
        
        # Concatenate scales
        multi_scale_features = torch.cat(scale_outputs, dim=-1)  # [batch_size, seq_len, hidden_dim]
        
        # Time-aware attention
        attn_out, _ = self.time_attention(
            multi_scale_features, multi_scale_features, multi_scale_features
        )
        
        # Residual connection
        attn_out = attn_out + multi_scale_features
        attn_out = self.final_norm(attn_out)
        
        # Temporal LSTM
        lstm_out, (hidden, cell) = self.temporal_lstm(attn_out)
        
        return lstm_out, hidden

class TFTBlock(nn.Module):
    """
    Temporal Fusion Transformer Block - для обработки новостных данных
    Основан на архитектуре TFT
    """
    
    def __init__(self, input_dim=389, hidden_dim=128, num_heads=8):
        super(TFTBlock, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Temporal self-attention
        self.temporal_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1)
        
        # Position-wise feed forward
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        
        # Layer normalization
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
    def forward(self, news_features):
        """
        news_features: [batch_size, input_dim] - новостные признаки
        static_features: [batch_size, hidden_dim] - статические признаки (опционально)
        """
        batch_size = news_features.shape[0]
        
        # Input projection
        x = self.input_projection(news_features)  # [batch_size, hidden_dim]
        
        # Temporal self-attention (treating features as sequence)
        x_expanded = x.unsqueeze(1)  # [batch_size, 1, hidden_dim]
        attn_out, _ = self.temporal_attention(x_expanded, x_expanded, x_expanded)
        attn_out = attn_out.squeeze(1)  # [batch_size, hidden_dim]
        
        # Residual connection and layer norm
        x = self.layer_norm1(x + attn_out)
        
        # Position-wise feed forward
        ff_out = self.feed_forward(x)
        
        # Residual connection and layer norm
        output = self.layer_norm2(x + ff_out)
        
        return output

class MetaModel(nn.Module):
    """
    Meta-Model - взвешивает прогнозы от TimesFM и TFT для MVP
    Выдает прогнозы: r̂t+1, R̂t+20, Pit (вероятность роста)
    """
    
    def __init__(self, hidden_dim=128, min_expert_weight=0.3):
        super().__init__()
        
        self.min_weight = min_expert_weight
        
        # Expert weighting network
        self.expert_weights = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 2),  # 2 эксперта: TimesFM и TFT
        )
        
        # Adaptive fusion
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Prediction heads for different horizons and tasks
        # Returns prediction (r̂t+1, R̂t+20) - для MVP
        self.returns_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2)  # 2 горизонта: t+1, t+20
        )
        
        # Growth probability prediction (Pit ∈ [0,1]) - для MVP
        self.probability_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2),  # Вероятности для t+1 и t+20
            nn.Sigmoid()  # Ограничиваем [0,1]
        )
        
        # Full horizon prediction head (для матрицы 19×21)
        self.full_horizon_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 21)  # 21 день: t+0 до t+20
        )
        
        # Full horizon probability head (вероятности роста для каждого дня)
        self.full_horizon_prob_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 21),  # 21 день: t+0 до t+20
            nn.Sigmoid()  # Ограничиваем [0,1]
        )
        
    def forward(self, timesfm_features, tft_features):
        """
        timesfm_features: [batch_size, hidden_dim] - признаки от TimesFM
        tft_features: [batch_size, hidden_dim] - признаки от TFT
        """
        # Объединение признаков
        combined_features = torch.cat([timesfm_features, tft_features], dim=-1)
        
        # Получаем логиты экспертов
        expert_logits = self.expert_weights(combined_features)
        
        # Применяем ограничения: каждый эксперт минимум 30%
        expert_weights = F.softmax(expert_logits, dim=-1)
        expert_weights = torch.clamp(expert_weights, min=self.min_weight, max=1.0 - self.min_weight)
        
        # Нормализация весов
        expert_weights = expert_weights / expert_weights.sum(dim=-1, keepdim=True)
        
        # Взвешенное объединение
        weighted_timesfm = timesfm_features * expert_weights[:, 0:1]
        weighted_tft = tft_features * expert_weights[:, 1:2]
        
        # Адаптивное слияние
        fused_features = self.fusion_layer(combined_features)
        
        # Итоговое объединение
        final_features = fused_features + weighted_timesfm + weighted_tft
        
        # Прогнозы доходности для t+1 и t+20 (MVP)
        returns_predictions = self.returns_head(final_features)  # [batch_size, 2]
        
        # Вероятности роста для t+1 и t+20 (MVP)
        growth_probabilities = self.probability_head(final_features)  # [batch_size, 2]
        
        # Полный горизонт прогнозов (для матрицы 19×21)
        full_horizon_returns = self.full_horizon_head(final_features)  # [batch_size, 21]
        full_horizon_probabilities = self.full_horizon_prob_head(final_features)  # [batch_size, 21]
        
        return {
            'returns': returns_predictions,  # [batch_size, 2] - r̂t+1, R̂t+20
            'probabilities': growth_probabilities,  # [batch_size, 2] - Pit для t+1, t+20
            'full_horizon_returns': full_horizon_returns,  # [batch_size, 21] - доходности t+0 до t+20
            'full_horizon_probabilities': full_horizon_probabilities,  # [batch_size, 21] - вероятности t+0 до t+20
            'expert_weights': expert_weights
        }

class HybridForecastingModel(nn.Module):
    """
    Гибридная модель с настоящими TimesFM и TFT компонентами для MVP
    """
    
    def __init__(self, time_series_features, news_features_dim=389, hidden_dim=128):
        super(HybridForecastingModel, self).__init__()
        
        # TimesFM Block - эксперт по временным рядам
        self.timesfm = TimesFMBlock(time_series_features, hidden_dim)
        
        # TFT Block - эксперт по новостям
        self.tft = TFTBlock(news_features_dim, hidden_dim)
        
        # Meta-Model - взвешивает мнения экспертов и выдает прогнозы
        self.meta_model = MetaModel(hidden_dim)
        
        # Feature extraction from TimesFM
        self.timesfm_extractor = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, time_series, news_features):
        """
        time_series: [batch_size, seq_len, time_features]
        news_features: [batch_size, news_features_dim]
        """
        # TimesFM эксперт - обработка временных рядов
        timesfm_out, timesfm_hidden = self.timesfm(time_series)
        timesfm_features = self.timesfm_extractor(timesfm_out[:, -1, :])  # [batch_size, hidden_dim]
        
        # TFT эксперт - обработка новостей
        tft_features = self.tft(news_features)
        
        # Meta-модель - взвешивание прогнозов и генерация выходов MVP
        outputs = self.meta_model(timesfm_features, tft_features)
        
        return outputs

class MVPFinancialForecaster:
    """MVP класс для финансового прогнозирования с TimesFM и TFT"""
    
    def __init__(self, symbol="AAPL", window_size=30, prediction_horizons=[1, 20], data_dir="data"):
        self.symbol = symbol
        self.window_size = window_size
        self.prediction_horizons = prediction_horizons  # [t+1, t+20]
        self.data_dir = data_dir
        self.news_processor = NewsProcessor()
        self.ts_processor = TimeSeriesProcessor(window_size=window_size, prediction_horizons=prediction_horizons)
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.artifacts_dir = "artifacts"
        
        # Создаем директории
        os.makedirs(self.artifacts_dir, exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "predictions"), exist_ok=True)
        
    def fetch_market_data(self, period="1y", use_new_data=True):
        """Получение рыночных данных"""
        if use_new_data:
            # Используем новые данные из data/new_data
            from data_loader import DataLoader
            loader = DataLoader()
            try:
                candles_df, news_df = loader.load_new_data()
                # Фильтруем по символу
                if 'Symbol' in candles_df.columns:
                    symbol_data = candles_df[candles_df['Symbol'] == self.symbol].copy()
                else:
                    symbol_data = candles_df.copy()
                
                if len(symbol_data) == 0:
                    print(f"⚠️ Данные для символа {self.symbol} не найдены, используем первый доступный")
                    symbol_data = candles_df.groupby('Symbol').first().reset_index()
                    if len(symbol_data) > 0:
                        symbol_data = symbol_data.iloc[0:1]
                
                return symbol_data
            except Exception as e:
                print(f"Ошибка загрузки новых данных: {e}")
                # Fallback к yfinance
                pass
        
        try:
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(period=period)
            return data
        except Exception as e:
            print(f"Ошибка получения данных: {e}")
            # Генерация синтетических данных для демонстрации
            dates = pd.date_range(start='2023-01-01', end='2024-01-01', freq='D')
            np.random.seed(42)
            price = 100 + np.cumsum(np.random.randn(len(dates)) * 0.5)
            data = pd.DataFrame({
                'Open': price * (1 + np.random.randn(len(dates)) * 0.01),
                'High': price * (1 + np.abs(np.random.randn(len(dates))) * 0.02),
                'Low': price * (1 - np.abs(np.random.randn(len(dates))) * 0.02),
                'Close': price,
                'Volume': np.random.randint(1000000, 10000000, len(dates))
            }, index=dates)
            return data
    
    def generate_synthetic_news(self, dates):
        """Генерация синтетических новостей для демонстрации"""
        news_data = []
        news_templates = [
            "Компания объявила о росте прибыли в квартале",
            "Рынок демонстрирует стабильный рост",
            "Эксперты прогнозируют снижение активности",
            "Технические индикаторы показывают позитивные сигналы",
            "Волатильность рынка остается высокой"
        ]
        
        for date in dates:
            news = {
                'date': date,
                'title': np.random.choice(news_templates),
                'sentiment': np.random.uniform(0, 1),
                'relevance': np.random.uniform(0.3, 1.0)
            }
            news_data.append(news)
        
        return pd.DataFrame(news_data)

    def load_news_data(self, use_new_data=True):
        """Загрузка новостных данных"""
        if use_new_data:
            from data_loader import DataLoader
            loader = DataLoader()
            try:
                candles_df, news_df = loader.load_new_data()
                # Фильтруем новости по символу если есть колонка tickers
                if 'tickers' in news_df.columns:
                    symbol_news = news_df[news_df['tickers'].fillna('').astype(str).str.contains(self.symbol, case=False, na=False)]
                else:
                    symbol_news = news_df.copy()
                
                return symbol_news
            except Exception as e:
                print(f"Ошибка загрузки новостных данных: {e}")
                # Fallback к синтетическим данным
                pass
        
        # Fallback к синтетическим данным
        dates = pd.date_range(start='2023-01-01', end='2024-01-01', freq='D')
        return self.generate_synthetic_news(dates)
    
    def prepare_news_features(self, news_df):
        """Подготовка признаков из новостей с эмбеддингами"""
        return self.news_processor.prepare_news_features(news_df, use_embeddings=True)
    
    def save_artifacts(self):
        """Сохранение всех артефактов для режима predict"""
        artifacts = {
            'model_state_dict': self.model.state_dict(),
            'ts_processor': self.ts_processor,
            'news_processor': self.news_processor,
            'symbol': self.symbol,
            'window_size': self.window_size,
            'prediction_horizons': self.prediction_horizons
        }
        
        artifacts_path = os.path.join(self.artifacts_dir, f"{self.symbol}_artifacts.pkl")
        with open(artifacts_path, 'wb') as f:
            pickle.dump(artifacts, f)
        
        print(f"Артефакты сохранены: {artifacts_path}")
    
    def continue_training(self, additional_market_data, additional_news_data, 
                         learning_rate=0.0001, epochs=50):
        """
        Продолжение обучения существующей модели на новых данных
        
        Args:
            additional_market_data: Дополнительные рыночные данные для обучения
            additional_news_data: Дополнительные новостные данные для обучения
            learning_rate: Скорость обучения для продолжения
            epochs: Количество эпох для продолжения обучения
        """
        print(f"🔄 Продолжение обучения модели для {self.symbol}...")
        
        if self.model is None:
            raise ValueError("Модель не инициализирована. Сначала загрузите артефакты.")
        
        # Подготовка дополнительных данных
        print("📊 Подготовка дополнительных данных...")
        additional_market_data = self.ts_processor.prepare_features(additional_market_data)
        features = ['Open', 'High', 'Low', 'Close', 'Volume', 'high_low_ratio', 
                   'open_close_ratio', 'sma_5', 'sma_10', 'sma_20', 'ema_5', 'ema_10',
                   'volatility_5', 'volatility_10', 'rsi', 'macd', 'bb_position']
        
        # Заполнение пропусков
        additional_market_data = additional_market_data.fillna(method='ffill').fillna(method='bfill')
        
        # Создание последовательностей
        X_time, y_dict = self.ts_processor.create_sequences(additional_market_data, features)
        
        if len(X_time) == 0:
            print("⚠️ Недостаточно дополнительных данных для продолжения обучения")
            return
        
        # Подготовка новостных признаков
        X_news = []
        news_window_days = 7
        dates = additional_market_data.index.tolist()
        for i in range(len(X_time)):
            end_idx = self.ts_processor.window_size + i
            if end_idx < len(dates):
                end_date = dates[end_idx]
                start_date = end_date - pd.Timedelta(days=news_window_days)
                news_subset = additional_news_data.loc[(additional_news_data.index > start_date) & (additional_news_data.index <= end_date)] if not additional_news_data.empty else pd.DataFrame(columns=['title','sentiment','relevance'])
                news_features = self.prepare_news_features(news_subset)
                X_news.append(news_features)
            else:
                X_news.append(np.zeros(389))
        X_news = np.array(X_news)
        
        # Нормализация данных
        X_time_reshaped = X_time.reshape(-1, X_time.shape[-1])
        X_time_scaled = self.ts_processor.feature_scaler.transform(X_time_reshaped)
        X_time = X_time_scaled.reshape(X_time.shape)
        
        # Нормализация новостных признаков
        news_scaler = StandardScaler()
        X_news = news_scaler.fit_transform(X_news)
        
        # Подготовка тензоров
        X_time_tensor = torch.FloatTensor(X_time).to(self.device)
        X_news_tensor = torch.FloatTensor(X_news).to(self.device)
        
        y_tensors = {}
        for horizon in self.prediction_horizons:
            y_tensors[horizon] = torch.FloatTensor(y_dict[horizon]).to(self.device)
        
        # Настройка оптимизатора с меньшей скоростью обучения
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        returns_criterion = nn.MSELoss()
        prob_criterion = nn.BCELoss()
        
        print(f"🧠 Продолжение обучения на {len(X_time)} дополнительных образцах...")
        
        # Обучение
        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            outputs = self.model(X_time_tensor, X_news_tensor)
            returns_pred = outputs['returns']
            prob_pred = outputs['probabilities']
            
            # Вычисляем потери
            returns_loss = 0
            prob_loss = 0
            
            for i, horizon in enumerate(self.prediction_horizons):
                returns_loss += returns_criterion(returns_pred[:, i], y_tensors[horizon])
                growth_labels = (y_tensors[horizon] > 0).float()
                prob_loss += prob_criterion(prob_pred[:, i], growth_labels)
            
            total_loss = returns_loss + prob_loss
            
            # L2 регуляризация
            l2_lambda = 0.001
            l2_norm = sum(p.pow(2.0).sum() for p in self.model.parameters())
            total_loss = total_loss + l2_lambda * l2_norm
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            if epoch % 10 == 0:
                print(f"Эпоха {epoch:3d} | Loss: {total_loss.item():.6f}")
        
        print(f"✅ Продолжение обучения завершено")
        
        # Сохранение обновленных артефактов
        self.save_artifacts()
    
    def load_artifacts(self):
        """Загрузка артефактов для режима predict"""
        artifacts_path = os.path.join(self.artifacts_dir, f"{self.symbol}_artifacts.pkl")
        
        if not os.path.exists(artifacts_path):
            raise FileNotFoundError(f"Артефакты не найдены: {artifacts_path}")
        
        # Временно добавляем старый путь для совместимости с pickle
        import sys
        old_path = sys.path.copy()
        sys.path.insert(0, '.')  # Добавляем корневую папку для поиска main_with_timesfm_tft
        
        try:
            with open(artifacts_path, 'rb') as f:
                artifacts = pickle.load(f)
        except Exception as e:
            # Восстанавливаем оригинальный путь
            sys.path = old_path
            raise Exception(f"Ошибка загрузки артефактов {artifacts_path}: {e}")
        finally:
            # Восстанавливаем оригинальный путь
            sys.path = old_path
        
        # Восстанавливаем процессоры
        self.ts_processor = artifacts['ts_processor']
        self.news_processor = artifacts['news_processor']
        
        # Восстанавливаем параметры
        self.window_size = artifacts['window_size']
        self.prediction_horizons = artifacts['prediction_horizons']
        
        # Создаем и загружаем модель
        time_features = 17  # Количество признаков временных рядов
        news_features = 389  # Количество новостных признаков
        
        self.model = HybridForecastingModel(
            time_series_features=time_features,
            news_features_dim=news_features,
            hidden_dim=128
        ).to(self.device)
        
        try:
            self.model.load_state_dict(artifacts['model_state_dict'])
            self.model.eval()
        except Exception as e:
            print(f"⚠️ Ошибка загрузки state_dict для {self.symbol}: {e}")
            print("🔄 Попытка загрузки с strict=False...")
            try:
                # Пытаемся загрузить с strict=False (пропускаем отсутствующие ключи)
                missing_keys, unexpected_keys = self.model.load_state_dict(artifacts['model_state_dict'], strict=False)
                if missing_keys:
                    print(f"⚠️ Отсутствующие ключи: {missing_keys}")
                if unexpected_keys:
                    print(f"⚠️ Неожиданные ключи: {unexpected_keys}")
                self.model.eval()
                print("✅ Модель загружена с предупреждениями")
            except Exception as e2:
                raise Exception(f"Не удалось загрузить модель для {self.symbol}: {e2}")
        
        print(f"Артефакты загружены: {artifacts_path}")
    
    def train_model(self, X_time_train, X_news_train, y_train_dict, X_time_val=None, X_news_val=None, y_val_dict=None):
        """Обучение модели с валидацией для MVP горизонтов"""
        start_time = time.time()
        
        # Определение архитектуры
        time_features = X_time_train.shape[2]
        news_features = X_news_train.shape[1]
        
        self.model = HybridForecastingModel(
            time_series_features=time_features,
            news_features_dim=news_features,
            hidden_dim=128
        ).to(self.device)
        
        # Оптимизатор и функции потерь
        optimizer = optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        returns_criterion = nn.MSELoss()  # Для прогнозов доходности
        prob_criterion = nn.BCELoss()     # Для вероятностей роста
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        # Подготовка тензоров для TRAIN
        X_time_train_tensor = torch.FloatTensor(X_time_train).to(self.device)
        X_news_train_tensor = torch.FloatTensor(X_news_train).to(self.device)
        
        # Тензоры целевых переменных для каждого горизонта
        y_train_tensors = {}
        for horizon in self.prediction_horizons:
            y_train_tensors[horizon] = torch.FloatTensor(y_train_dict[horizon]).to(self.device)
        
        # Подготовка тензоров для VAL
        use_validation = (X_time_val is not None and X_news_val is not None and y_val_dict is not None)
        if use_validation:
            X_time_val_tensor = torch.FloatTensor(X_time_val).to(self.device)
            X_news_val_tensor = torch.FloatTensor(X_news_val).to(self.device)
            y_val_tensors = {}
            for horizon in self.prediction_horizons:
                y_val_tensors[horizon] = torch.FloatTensor(y_val_dict[horizon]).to(self.device)
        
            best_val_loss = float('inf')
        
        # Обучение
        epochs = 100  # Уменьшено для MVP (ограничение 60 минут)
        patience = 15
        patience_counter = 0
        train_losses = []
        val_losses = [] 
        
        print("Начинаем обучение MVP модели...")
        
        for epoch in range(epochs):
            # TRAIN phase
            self.model.train()
            optimizer.zero_grad()
            
            outputs = self.model(X_time_train_tensor, X_news_train_tensor)
            returns_pred = outputs['returns']
            prob_pred = outputs['probabilities']
            
            # Вычисляем потери для каждого горизонта
            returns_loss = 0
            prob_loss = 0
            
            for i, horizon in enumerate(self.prediction_horizons):
                # Потеря для прогноза доходности
                returns_loss += returns_criterion(returns_pred[:, i], y_train_tensors[horizon])
                
                # Потеря для вероятности роста (бинарная классификация)
                # Преобразуем доходность в бинарные метки (рост/падение)
                growth_labels = (y_train_tensors[horizon] > 0).float()
                prob_loss += prob_criterion(prob_pred[:, i], growth_labels)
            
            # Общая потеря
            train_loss = returns_loss + prob_loss
            
            # Добавляем L2 регуляризацию
            l2_lambda = 0.001
            l2_norm = sum(p.pow(2.0).sum() for p in self.model.parameters())
            train_loss = train_loss + l2_lambda * l2_norm
            
            train_loss.backward()
            
            # Добавляем gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses.append(train_loss.item())
            
            # VALIDATION phase
            if use_validation:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_time_val_tensor, X_news_val_tensor)
                    val_returns_pred = val_outputs['returns']
                    val_prob_pred = val_outputs['probabilities']
                    
                    # Вычисляем потери для валидации
                    val_returns_loss = 0
                    val_prob_loss = 0
                    
                    for i, horizon in enumerate(self.prediction_horizons):
                        val_returns_loss += returns_criterion(val_returns_pred[:, i], y_val_tensors[horizon])
                        growth_labels = (y_val_tensors[horizon] > 0).float()
                        val_prob_loss += prob_criterion(val_prob_pred[:, i], growth_labels)
                    
                    val_loss = val_returns_loss + val_prob_loss
                
                val_losses.append(val_loss.item())
                scheduler.step(val_loss)
                
                current_loss = val_loss.item()
                log_msg = f"Эпоха {epoch:3d} | Train: {train_loss.item():.6f} | Val: {val_loss.item():.6f}"
                
                # Анализ весов экспертов каждые 25 эпох
                if epoch % 25 == 0:
                    expert_weights = val_outputs['expert_weights']
                    avg_timesfm_weight = torch.mean(expert_weights[:, 0]).item()
                    avg_tft_weight = torch.mean(expert_weights[:, 1]).item()
                    log_msg += f" | TimesFM: {avg_timesfm_weight:.3f}, TFT: {avg_tft_weight:.3f}"
            
            else:
                scheduler.step(train_loss)
                current_loss = train_loss.item()
                log_msg = f"Эпоха {epoch:3d} | Train Loss: {train_loss.item():.6f}"
                
            # Логирование каждые 20 эпох
            if epoch % 20 == 0:
                print(log_msg)                  
            
            # Проверка времени выполнения (ограничение 60 минут)
            elapsed_time = time.time() - start_time
            if elapsed_time > 3600:  # 60 минут в секундах
                print(f"⏰ Превышено ограничение времени (60 мин). Остановка на эпохе {epoch}")
                break
            
            # Ранняя остановка
            if current_loss < best_val_loss:
                best_val_loss = current_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"🎯 Ранняя остановка на эпохе {epoch}, лучший loss: {best_val_loss:.6f}")
                self.model.load_state_dict(best_model_state)
                break
        
        training_time = time.time() - start_time
        print(f"✅ Обучение завершено за {training_time:.1f} сек. Лучший loss: {best_val_loss:.6f}")
            
        return train_losses, val_losses if use_validation else train_losses, []
    
    def evaluate_with_mvp_metrics(self, X_time_test, X_news_test, y_test_dict):
        """Оценка модели с использованием MVP метрик"""
        from evaluation_metrics import MVP_EvaluationMetrics
        
        print("📊 Оценка модели с MVP метриками...")
        
        # Получение предсказаний
        self.model.eval()
        with torch.no_grad():
            X_time_tensor = torch.FloatTensor(X_time_test).to(self.device)
            X_news_tensor = torch.FloatTensor(X_news_test).to(self.device)
            outputs = self.model(X_time_tensor, X_news_tensor)
        
        # Извлечение предсказаний
        returns_pred = outputs['returns'].cpu().numpy()
        probabilities_pred = outputs['probabilities'].cpu().numpy()
        
        # Денормализация прогнозов доходности
        returns_denorm = {}
        for i, horizon in enumerate(self.prediction_horizons):
            returns_denorm[horizon] = self.ts_processor.denormalize_predictions(returns_pred[:, i], horizon)
        
        # Подготовка данных для оценки
        results = {}
        for i, horizon in enumerate(self.prediction_horizons):
            horizon_key = f'horizon_{horizon}'
            results[horizon_key] = {
                'y_true': y_test_dict[horizon],
                'y_pred_returns': returns_denorm[horizon],
                'y_pred_proba': probabilities_pred[:, i]
            }
        
        # Расчет MVP метрик
        evaluator = MVP_EvaluationMetrics()
        evaluation_results = evaluator.evaluate_predictions(results)
        
        return evaluation_results
    
    def train_mode(self, market_data, news_data):
        """Режим train: обучение модели и сохранение артефактов"""
        print(f"🚀 Запуск режима TRAIN для {self.symbol}")
        start_time = time.time()
        
        # 1. Подготовка данных
        print("📊 Подготовка данных...")
        market_data = self.ts_processor.prepare_features(market_data)
        features = ['Open', 'High', 'Low', 'Close', 'Volume', 'high_low_ratio', 
                   'open_close_ratio', 'sma_5', 'sma_10', 'sma_20', 'ema_5', 'ema_10',
                   'volatility_5', 'volatility_10', 'rsi', 'macd', 'bb_position']
        
        # Заполнение пропусков
        market_data = market_data.fillna(method='ffill').fillna(method='bfill')
        
        # Длина данных должна быть > window + max_horizon
        if len(market_data) < (self.ts_processor.window_size + max(self.prediction_horizons) + 1):
            raise ValueError("Недостаточно данных для обучения: слишком короткая история")
        
        # 2. Создание последовательностей
        X_time, y_dict = self.ts_processor.create_sequences(market_data, features)
        
        if len(X_time) == 0:
            raise ValueError("Недостаточно сформированных последовательностей для обучения")
        
        # Подготовка новостных признаков с окном последних дней (например, 7)
        X_news = []
        news_window_days = 7
        dates = market_data.index.tolist()
        for i in range(len(X_time)):
            end_idx = self.ts_processor.window_size + i
            if end_idx < len(dates):
                end_date = dates[end_idx]
                start_date = end_date - pd.Timedelta(days=news_window_days)
                news_subset = news_data.loc[(news_data.index > start_date) & (news_data.index <= end_date)] if not news_data.empty else pd.DataFrame(columns=['title','sentiment','relevance'])
                news_features = self.prepare_news_features(news_subset)
                X_news.append(news_features)
            else:
                X_news.append(np.zeros(389))
        X_news = np.array(X_news)
        
        # 3. Разделение на train/val/test (70%/15%/15%)
        total_size = len(X_time)
        train_size = int(total_size * 0.7)
        val_size = int(total_size * 0.15)
        
        X_time_train, X_time_temp = X_time[:train_size], X_time[train_size:]
        X_news_train, X_news_temp = X_news[:train_size], X_news[train_size:]
        y_train_dict = {h: y_dict[h][:train_size] for h in self.prediction_horizons}
        y_temp_dict = {h: y_dict[h][train_size:] for h in self.prediction_horizons}
        
        X_time_val, X_time_test = X_time_temp[:val_size], X_time_temp[val_size:]
        X_news_val, X_news_test = X_news_temp[:val_size], X_news_temp[val_size:]
        y_val_dict = {h: y_temp_dict[h][:val_size] for h in self.prediction_horizons}
        y_test_dict = {h: y_temp_dict[h][val_size:] for h in self.prediction_horizons}
        
        print(f"Размеры: Train {len(X_time_train)}, Val {len(X_time_val)}, Test {len(X_time_test)}")
            
        # 4. Нормализация
        X_time_train_reshaped = X_time_train.reshape(-1, X_time_train.shape[-1])
        X_time_train_scaled = self.ts_processor.feature_scaler.fit_transform(X_time_train_reshaped)
        X_time_train = X_time_train_scaled.reshape(X_time_train.shape)
        
        X_time_val_reshaped = X_time_val.reshape(-1, X_time_val.shape[-1])
        X_time_val_scaled = self.ts_processor.feature_scaler.transform(X_time_val_reshaped)
        X_time_val = X_time_val_scaled.reshape(X_time_val.shape)
        
        X_time_test_reshaped = X_time_test.reshape(-1, X_time_test.shape[-1])
        X_time_test_scaled = self.ts_processor.feature_scaler.transform(X_time_test_reshaped)
        X_time_test = X_time_test_scaled.reshape(X_time_test.shape)
        
        # Нормализация новостных признаков
        news_scaler = StandardScaler()
        X_news_train = news_scaler.fit_transform(X_news_train)
        X_news_val = news_scaler.transform(X_news_val)
        X_news_test = news_scaler.transform(X_news_test)
        
        # 5. Обучение
        print("🧠 Обучение модели...")
        self.train_model(X_time_train, X_news_train, y_train_dict, X_time_val, X_news_val, y_val_dict)
        
        # 6. Сохранение артефактов
        print("💾 Сохранение артефактов...")
        self.save_artifacts()
        
        # 7. Оценка на тестовых данных с MVP метриками
        print("📈 Оценка на тестовых данных с MVP метриками...")
        test_results = self.evaluate_with_mvp_metrics(X_time_test, X_news_test, y_test_dict)
        
        train_time = time.time() - start_time
        print(f"✅ Режим TRAIN завершен за {train_time:.1f} сек")
        
        return {
            'train_time': train_time,
            'test_results': test_results,
            'data_shapes': {
                'train': X_time_train.shape,
                'val': X_time_val.shape,
                'test': X_time_test.shape
            }
        }
    
    def predict_mode(self, market_data, news_data):
        """Режим predict: загрузка артефактов и выполнение прогнозов"""
        print(f"🔮 Запуск режима PREDICT для {self.symbol}")
        start_time = time.time()
        
        # 1. Загрузка артефактов
        print("📂 Загрузка артефактов...")
        self.load_artifacts()
        
        # 2. Подготовка данных для прогноза
        print("📊 Подготовка данных для прогноза...")
        market_data = self.ts_processor.prepare_features(market_data)
        features = ['Open', 'High', 'Low', 'Close', 'Volume', 'high_low_ratio', 
                   'open_close_ratio', 'sma_5', 'sma_10', 'sma_20', 'ema_5', 'ema_10',
                   'volatility_5', 'volatility_10', 'rsi', 'macd', 'bb_position']
        
        market_data = market_data.fillna(method='ffill').fillna(method='bfill')
        
        # 3. Получение последних данных для прогноза
        last_sequence = market_data[features].iloc[-self.window_size:].values
        last_sequence = np.expand_dims(last_sequence, axis=0)
        
        # Нормализация
        last_sequence_reshaped = last_sequence.reshape(-1, last_sequence.shape[-1])
        last_sequence_scaled = self.ts_processor.feature_scaler.transform(last_sequence_reshaped)
        last_sequence = last_sequence_scaled.reshape(last_sequence.shape)
        
        # 4. Подготовка новостных признаков (окно последних дней)
        if not news_data.empty:
            end_date = market_data.index[-1]
            start_date = end_date - pd.Timedelta(days=7)
            news_subset = news_data.loc[(news_data.index > start_date) & (news_data.index <= end_date)]
        else:
            news_subset = pd.DataFrame(columns=['title','sentiment','relevance'])
        news_features = self.prepare_news_features(news_subset)
        news_features = np.expand_dims(news_features, axis=0)
        
        # 5. Прогнозирование
        print("🔮 Выполнение прогнозов...")
        self.model.eval()
        with torch.no_grad():
            X_time_tensor = torch.FloatTensor(last_sequence).to(self.device)
            X_news_tensor = torch.FloatTensor(news_features).to(self.device)
            outputs = self.model(X_time_tensor, X_news_tensor)
        
        # 6. Денормализация прогнозов
        returns_pred = outputs['returns'].cpu().numpy().squeeze()
        probabilities = outputs['probabilities'].cpu().numpy().squeeze()
        expert_weights = outputs['expert_weights'].cpu().numpy().squeeze()
        
        # Денормализация прогнозов доходности
        returns_denorm = {}
        for i, horizon in enumerate(self.prediction_horizons):
            returns_denorm[horizon] = self.ts_processor.denormalize_predictions([returns_pred[i]], horizon)[0]
        
        predictions = {
            'r_t_plus_1': returns_denorm[1],      # r̂t+1
            'R_t_plus_20': returns_denorm[20],    # R̂t+20
            'P_t_plus_1': probabilities[0],       # Pit для t+1
            'P_t_plus_20': probabilities[1],      # Pit для t+20
            'expert_weights': expert_weights,
            'symbol': self.symbol
        }
        
        predict_time = time.time() - start_time
        print(f"✅ Режим PREDICT завершен за {predict_time:.1f} сек")
        
        return predictions
    
    def save_predictions_to_csv(self, predictions_list, filename="predictions.csv"):
        """Сохранение прогнозов в CSV формат для MVP"""
        results = []
        
        for pred in predictions_list:
            result_row = {
                'symbol': pred['symbol'],
                'r_t_plus_1': pred['r_t_plus_1'],
                'R_t_plus_20': pred['R_t_plus_20'],
                'P_t_plus_1': pred['P_t_plus_1'],
                'P_t_plus_20': pred['P_t_plus_20']
            }
            results.append(result_row)
        
        df = pd.DataFrame(results)
        df.to_csv(filename, index=False)
        print(f"📄 Прогнозы сохранены в {filename}")
        
        return df
    
    def generate_csv_output(self, predictions_list, output_file="mvp_predictions.csv"):
        """Генерация CSV файла с прогнозами для MVP"""
        df = self.save_predictions_to_csv(predictions_list, output_file)
        
        print("\n📊 Результаты прогнозирования:")
        print(df.to_string(index=False))
        
        return df
    
    def predict_matrix_for_tickers(self, tickers: List[str], market_data: pd.DataFrame, 
                                 news_data: pd.DataFrame) -> pd.DataFrame:
        """
        Генерация матрицы прогнозов для списка тикеров
        
        Args:
            tickers: Список тикеров для прогнозирования
            market_data: Рыночные данные
            news_data: Новостные данные
            
        Returns:
            DataFrame с матрицей прогнозов (тикеры × дни)
        """
        print(f"🔮 Генерация матрицы прогнозов для {len(tickers)} тикеров...")
        
        # Создаем матрицу результатов
        days = [f"t+{d}" for d in range(21)]  # t+0 до t+20
        results_matrix = []
        
        for symbol in tickers:
            print(f"   Обработка {symbol}...")
            
            try:
                # Фильтруем данные по символу
                symbol_candles = market_data[market_data['Symbol'] == symbol] if 'Symbol' in market_data.columns else market_data
                symbol_news = news_data[news_data['tickers'].fillna('').astype(str).str.contains(symbol, case=False, na=False)] if 'tickers' in news_data.columns else news_data
                
                if len(symbol_candles) == 0:
                    print(f"     ⚠️ Нет данных для {symbol}, заполняем нулями")
                    row = [0.0] * 21
                else:
                    # Создаем временный прогнозист для этого символа
                    temp_forecaster = MVPFinancialForecaster(symbol=symbol)
                    
                    # Загружаем артефакты если есть
                    artifact_path = f"artifacts/{symbol}_artifacts.pkl"
                    if os.path.exists(artifact_path):
                        temp_forecaster.load_artifacts()
                    else:
                        print(f"     ⚠️ Артефакты для {symbol} не найдены, используем общую модель")
                        # Можно использовать предобученную модель или обучить на лету
                        continue
                    
                    # Получаем прогнозы
                    predictions = temp_forecaster.predict_mode(symbol_candles, symbol_news)
                    
                    # Извлекаем полный горизонт прогнозов
                    if 'full_horizon_returns' in predictions:
                        row = predictions['full_horizon_returns'].tolist()
                    else:
                        # Fallback к MVP прогнозам
                        row = [0.0] * 21
                        row[1] = predictions.get('r_t_plus_1', 0.0)
                        row[20] = predictions.get('R_t_plus_20', 0.0)
                
                # Добавляем символ в начало строки
                results_matrix.append([symbol] + row)
                
            except Exception as e:
                print(f"     ❌ Ошибка для {symbol}: {e}")
                # Заполняем нулями при ошибке
                results_matrix.append([symbol] + [0.0] * 21)
        
        # Создаем DataFrame
        columns = ['symbol'] + days
        df = pd.DataFrame(results_matrix, columns=columns)
        
        print(f"✅ Матрица прогнозов создана: {df.shape}")
        return df
    
    def save_matrix_predictions(self, matrix_df: pd.DataFrame, filename: str = "matrix_predictions.csv"):
        """Сохранение матрицы прогнозов в CSV"""
        output_path = os.path.join(self.data_dir, "predictions", filename)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        matrix_df.to_csv(output_path, index=False)
        
        print(f"📄 Матрица прогнозов сохранена: {output_path}")
        print(f"📊 Размер матрицы: {matrix_df.shape[0]} тикеров × {matrix_df.shape[1]-1} дней")
        
        return output_path
        
        

def main():
    """Основная функция для MVP"""
    parser = argparse.ArgumentParser(description='MVP Financial Forecasting with TimesFM and TFT')
    parser.add_argument('--mode', type=str, choices=['train', 'predict'], required=True,
                       help='Режим работы: train или predict')
    parser.add_argument('--symbol', type=str, default='SBER',
                       help='Символ актива для прогнозирования')
    parser.add_argument('--period', type=str, default='1y',
                       help='Период исторических данных')
    parser.add_argument('--output', type=str, default='mvp_predictions.csv',
                       help='Имя выходного CSV файла')
    parser.add_argument('--use_new_data', action='store_true', default=True,
                       help='Использовать новые данные из data/new_data')
    
    args = parser.parse_args()
    
    print(f"🚀 Запуск MVP Financial Forecasting")
    print(f"Режим: {args.mode}")
    print(f"Символ: {args.symbol}")
    print(f"Новые данные: {args.use_new_data}")
    print(f"Воспроизводимость: RANDOM_SEED={RANDOM_SEED}")
    
    # Инициализация прогнозиста
    forecaster = MVPFinancialForecaster(symbol=args.symbol)
    
    if args.use_new_data:
        # Используем новые данные с правильным разделением по дате
        from data_loader import DataLoader
        loader = DataLoader()
        
        print("📊 Загрузка новых данных...")
        candles_df, news_df = loader.load_new_data()
        
        print("📅 Разделение данных по дате 8 сентября 2024...")
        train_candles, test_candles, train_news, test_news = loader.split_data_by_date(candles_df, news_df)
        
        # Фильтруем по символу
        if 'Symbol' in train_candles.columns:
            train_candles = train_candles[train_candles['Symbol'] == args.symbol]
            test_candles = test_candles[test_candles['Symbol'] == args.symbol]
        
        if 'tickers' in train_news.columns:
            train_news = train_news[train_news['tickers'].fillna('').astype(str).str.contains(args.symbol, case=False, na=False)]
            test_news = test_news[test_news['tickers'].fillna('').astype(str).str.contains(args.symbol, case=False, na=False)]
        
        if args.mode == 'train':
            # Обучение только на данных до 8 сентября
            print("🎯 Обучение на данных до 8 сентября 2024...")
            results = forecaster.train_mode(train_candles, train_news)
            print(f"\n✅ Обучение завершено за {results['train_time']:.1f} сек")
            
        elif args.mode == 'predict':
            # Прогнозирование на данных после 8 сентября
            print("🔮 Прогнозирование на данных после 8 сентября 2024...")
            predictions = forecaster.predict_mode(test_candles, test_news)
            
            # Сохранение в CSV
            forecaster.generate_csv_output([predictions], args.output)
            
            print(f"\n🎯 Прогнозы для {args.symbol}:")
            print(f"  r̂t+1 (доходность завтра): {predictions['r_t_plus_1']:.4f}")
            print(f"  R̂t+20 (доходность за 20 дней): {predictions['R_t_plus_20']:.4f}")
            print(f"  Pit+1 (вероятность роста завтра): {predictions['P_t_plus_1']:.3f}")
            print(f"  Pit+20 (вероятность роста за 20 дней): {predictions['P_t_plus_20']:.3f}")
            
            results = predictions
    else:
        # Старый режим работы
        print("📊 Получение рыночных данных...")
        market_data = forecaster.fetch_market_data(period=args.period, use_new_data=False)
        
        print("📰 Подготовка новостных данных...")
        news_data = forecaster.load_news_data(use_new_data=False)
        
        if args.mode == 'train':
            # Режим обучения
            results = forecaster.train_mode(market_data, news_data)
            print(f"\n✅ Обучение завершено за {results['train_time']:.1f} сек")
            
        elif args.mode == 'predict':
            # Режим прогнозирования
            predictions = forecaster.predict_mode(market_data, news_data)
            
            # Сохранение в CSV
            forecaster.generate_csv_output([predictions], args.output)
            
            print(f"\n🎯 Прогнозы для {args.symbol}:")
            print(f"  r̂t+1 (доходность завтра): {predictions['r_t_plus_1']:.4f}")
            print(f"  R̂t+20 (доходность за 20 дней): {predictions['R_t_plus_20']:.4f}")
            print(f"  Pit+1 (вероятность роста завтра): {predictions['P_t_plus_1']:.3f}")
            print(f"  Pit+20 (вероятность роста за 20 дней): {predictions['P_t_plus_20']:.3f}")
            
            results = predictions
    
    return results

if __name__ == "__main__":
    results = main()
