#!/usr/bin/env python3
"""
Dashboard для генерации матрицы прогнозов 19×21
Позволяет вводить тикеры и получать прогнозы на каждый день от t+0 до t+20
"""

import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
from typing import List, Dict
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.data_loader import DataLoader
from core.main_with_timesfm_tft import MVPFinancialForecaster

class MatrixForecastDashboard:
    """Dashboard для генерации матрицы прогнозов"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.loader = DataLoader(data_dir)
        self.available_tickers = []
        self.market_data = None
        self.news_data = None
        
    def load_data(self):
        """Загрузка данных"""
        try:
            self.market_data, self.news_data = self.loader.load_new_data()
            if 'Symbol' in self.market_data.columns:
                self.available_tickers = sorted(self.market_data['Symbol'].unique())
            else:
                self.available_tickers = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
            return True
        except Exception as e:
            st.error(f"Ошибка загрузки данных: {e}")
            return False
    
    def generate_matrix_predictions(self, selected_tickers: List[str]) -> pd.DataFrame:
        """Генерация матрицы прогнозов для выбранных тикеров"""
        if not selected_tickers:
            return pd.DataFrame()
        
        forecaster = MVPFinancialForecaster()
        matrix_df = forecaster.predict_matrix_for_tickers(
            selected_tickers, 
            self.market_data, 
            self.news_data
        )
        
        return matrix_df
    
    def plot_matrix_heatmap(self, matrix_df: pd.DataFrame):
        """Визуализация матрицы прогнозов"""
        if matrix_df.empty:
            return None
        
        # Подготавливаем данные для heatmap
        data_for_plot = matrix_df.set_index('symbol').iloc[:, :21]  # t+0 до t+20
        
        # Создаем heatmap
        fig, ax = plt.subplots(figsize=(15, 8))
        sns.heatmap(
            data_for_plot, 
            annot=True, 
            fmt='.3f', 
            cmap='RdYlBu_r', 
            center=0,
            ax=ax,
            cbar_kws={'label': 'Прогнозируемая доходность'}
        )
        
        ax.set_title('Матрица прогнозов доходности (19×21)', fontsize=16, fontweight='bold')
        ax.set_xlabel('Дни прогноза (t+0 до t+20)', fontsize=12)
        ax.set_ylabel('Тикеры', fontsize=12)
        
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        return fig
    
    def run_streamlit_dashboard(self):
        """Запуск Streamlit dashboard"""
        st.set_page_config(
            page_title="Matrix Forecast Dashboard", 
            page_icon="📊", 
            layout="wide"
        )
        
        st.title("📊 Matrix Forecast Dashboard")
        st.markdown("**Генерация матрицы прогнозов 19×21 для выбранных тикеров**")
        st.markdown("---")
        
        # Загрузка данных
        if not self.load_data():
            st.stop()
        
        # Sidebar для выбора тикеров
        st.sidebar.header("🎯 Выбор тикеров")
        st.sidebar.markdown(f"**Доступно тикеров:** {len(self.available_tickers)}")
        
        # Множественный выбор тикеров
        selected_tickers = st.sidebar.multiselect(
            "Выберите тикеры для прогнозирования:",
            options=self.available_tickers,
            default=self.available_tickers[:5] if len(self.available_tickers) >= 5 else self.available_tickers,
            help="Выберите до 19 тикеров для генерации матрицы"
        )
        
        # Ограничение на количество тикеров
        if len(selected_tickers) > 19:
            st.sidebar.warning("⚠️ Выбрано больше 19 тикеров. Будут использованы первые 19.")
            selected_tickers = selected_tickers[:19]
        
        st.sidebar.markdown(f"**Выбрано тикеров:** {len(selected_tickers)}")
        
        # Основная область
        if not selected_tickers:
            st.info("👆 Выберите тикеры в боковой панели для генерации прогнозов")
            return
        
        # Кнопка генерации прогнозов
        if st.button("🚀 Сгенерировать матрицу прогнозов", type="primary"):
            with st.spinner("Генерация прогнозов..."):
                start_time = time.time()
                
                # Генерация матрицы
                matrix_df = self.generate_matrix_predictions(selected_tickers)
                
                generation_time = time.time() - start_time
                
                if not matrix_df.empty:
                    st.success(f"✅ Матрица прогнозов сгенерирована за {generation_time:.2f} сек")
                    
                    # Отображение результатов
                    st.subheader("📈 Результаты прогнозирования")
                    
                    # Таблица с результатами
                    st.dataframe(
                        matrix_df, 
                        use_container_width=True,
                        height=400
                    )
                    
                    # Визуализация
                    st.subheader("🔥 Heatmap прогнозов")
                    fig = self.plot_matrix_heatmap(matrix_df)
                    if fig:
                        st.pyplot(fig)
                    
                    # Статистика
                    st.subheader("📊 Статистика прогнозов")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "Средняя доходность t+1", 
                            f"{matrix_df['t+1'].mean():.4f}",
                            delta=f"{matrix_df['t+1'].std():.4f} (стд. откл.)"
                        )
                    
                    with col2:
                        st.metric(
                            "Средняя доходность t+20", 
                            f"{matrix_df['t+20'].mean():.4f}",
                            delta=f"{matrix_df['t+20'].std():.4f} (стд. откл.)"
                        )
                    
                    with col3:
                        st.metric(
                            "Размер матрицы", 
                            f"{matrix_df.shape[0]}×{matrix_df.shape[1]-1}",
                            delta=f"Тикеры × Дни"
                        )
                    
                    # Сохранение результатов
                    if st.button("💾 Сохранить матрицу в CSV"):
                        forecaster = MVPFinancialForecaster()
                        output_path = forecaster.save_matrix_predictions(
                            matrix_df, 
                            f"matrix_predictions_{len(selected_tickers)}_tickers.csv"
                        )
                        st.success(f"📄 Матрица сохранена: {output_path}")
                    
                    # Детальный анализ по тикерам
                    st.subheader("🔍 Детальный анализ по тикерам")
                    
                    selected_ticker = st.selectbox(
                        "Выберите тикер для детального анализа:",
                        options=selected_tickers
                    )
                    
                    if selected_ticker:
                        ticker_data = matrix_df[matrix_df['symbol'] == selected_ticker].iloc[0]
                        
                        # График прогноза для выбранного тикера
                        fig, ax = plt.subplots(figsize=(12, 6))
                        days = [f"t+{d}" for d in range(21)]
                        returns = [ticker_data[day] for day in days]
                        
                        ax.plot(range(21), returns, marker='o', linewidth=2, markersize=4)
                        ax.set_xlabel('Дни прогноза')
                        ax.set_ylabel('Прогнозируемая доходность')
                        ax.set_title(f'Прогноз доходности для {selected_ticker}')
                        ax.grid(True, alpha=0.3)
                        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
                        
                        plt.xticks(range(0, 21, 2), [f"t+{d}" for d in range(0, 21, 2)])
                        plt.tight_layout()
                        st.pyplot(fig)
                        
                        # Статистика по тикеру
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Мин. доходность", f"{min(returns):.4f}")
                        with col2:
                            st.metric("Макс. доходность", f"{max(returns):.4f}")
                        with col3:
                            st.metric("Средняя доходность", f"{np.mean(returns):.4f}")
                        with col4:
                            st.metric("Волатильность", f"{np.std(returns):.4f}")
                
                else:
                    st.error("❌ Не удалось сгенерировать матрицу прогнозов")

def main():
    """Основная функция для запуска dashboard"""
    parser = argparse.ArgumentParser(description='Matrix Forecast Dashboard')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Директория с данными')
    
    args = parser.parse_args()
    
    dashboard = MatrixForecastDashboard(data_dir=args.data_dir)
    dashboard.run_streamlit_dashboard()

if __name__ == "__main__":
    main()
