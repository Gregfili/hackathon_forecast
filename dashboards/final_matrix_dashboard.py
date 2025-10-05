#!/usr/bin/env python3
"""
Финальный Dashboard для работы с матрицей прогнозов 19×21
Интерактивный интерфейс для генерации и анализа прогнозов
"""

import os
import sys
import time
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.data_loader import DataLoader
from core.main_with_timesfm_tft import MVPFinancialForecaster

class FinalMatrixDashboard:
    """Финальный dashboard для матрицы прогнозов"""
    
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
    
    def create_heatmap_plot(self, matrix_df: pd.DataFrame):
        """Создание интерактивной heatmap"""
        if matrix_df.empty:
            return None
        
        # Подготавливаем данные для heatmap
        data_for_plot = matrix_df.set_index('symbol').iloc[:, :21]  # t+0 до t+20
        
        # Создаем интерактивную heatmap с Plotly
        fig = px.imshow(
            data_for_plot.values,
            labels=dict(x="Дни прогноза", y="Тикеры", color="Доходность"),
            x=[f"t+{d}" for d in range(21)],
            y=data_for_plot.index.tolist(),
            color_continuous_scale="RdYlBu_r",
            aspect="auto"
        )
        
        fig.update_layout(
            title="Матрица прогнозов доходности (19×21)",
            xaxis_title="Дни прогноза (t+0 до t+20)",
            yaxis_title="Тикеры",
            height=600
        )
        
        return fig
    
    def create_ticker_analysis_plot(self, matrix_df: pd.DataFrame, selected_ticker: str):
        """Создание детального анализа для выбранного тикера"""
        if matrix_df.empty or selected_ticker not in matrix_df['symbol'].values:
            return None
        
        ticker_data = matrix_df[matrix_df['symbol'] == selected_ticker].iloc[0]
        days = [f"t+{d}" for d in range(21)]
        returns = [ticker_data[day] for day in days]
        
        # Создаем график
        fig = go.Figure()
        
        # Основной график доходности
        fig.add_trace(go.Scatter(
            x=list(range(21)),
            y=returns,
            mode='lines+markers',
            name='Прогнозируемая доходность',
            line=dict(color='blue', width=2),
            marker=dict(size=6)
        ))
        
        # Линия нуля
        fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)
        
        fig.update_layout(
            title=f'Прогноз доходности для {selected_ticker}',
            xaxis_title='Дни прогноза',
            yaxis_title='Прогнозируемая доходность',
            xaxis=dict(tickmode='linear', tick0=0, dtick=2),
            height=400
        )
        
        return fig
    
    def create_comparison_plot(self, matrix_df: pd.DataFrame, selected_tickers: List[str]):
        """Создание сравнительного графика для выбранных тикеров"""
        if matrix_df.empty or len(selected_tickers) < 2:
            return None
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set1
        
        for i, ticker in enumerate(selected_tickers):
            if ticker in matrix_df['symbol'].values:
                ticker_data = matrix_df[matrix_df['symbol'] == ticker].iloc[0]
                days = [f"t+{d}" for d in range(21)]
                returns = [ticker_data[day] for day in days]
                
                fig.add_trace(go.Scatter(
                    x=list(range(21)),
                    y=returns,
                    mode='lines+markers',
                    name=ticker,
                    line=dict(color=colors[i % len(colors)], width=2),
                    marker=dict(size=4)
                ))
        
        # Линия нуля
        fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)
        
        fig.update_layout(
            title='Сравнение прогнозов доходности',
            xaxis_title='Дни прогноза',
            yaxis_title='Прогнозируемая доходность',
            xaxis=dict(tickmode='linear', tick0=0, dtick=2),
            height=500
        )
        
        return fig
    
    def run_dashboard(self):
        """Запуск основного dashboard"""
        st.set_page_config(
            page_title="Matrix Forecast Dashboard", 
            page_icon="📊", 
            layout="wide"
        )
        
        st.title("📊 Matrix Forecast Dashboard")
        st.markdown("**Генерация и анализ матрицы прогнозов 19×21 для финансовых тикеров**")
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
                    
                    # Сохраняем в session state
                    st.session_state.matrix_df = matrix_df
                    
                    # Отображение результатов
                    st.subheader("📈 Результаты прогнозирования")
                    
                    # Таблица с результатами
                    st.dataframe(
                        matrix_df, 
                        use_container_width=True,
                        height=400
                    )
                    
                    # Визуализация
                    st.subheader("🔥 Интерактивная Heatmap прогнозов")
                    heatmap_fig = self.create_heatmap_plot(matrix_df)
                    if heatmap_fig:
                        st.plotly_chart(heatmap_fig, use_container_width=True)
                    
                    # Статистика
                    st.subheader("📊 Статистика прогнозов")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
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
                    
                    with col4:
                        non_zero_count = (matrix_df.iloc[:, 1:] != 0).sum().sum()
                        total_values = matrix_df.shape[0] * (matrix_df.shape[1] - 1)
                        st.metric(
                            "Ненулевых значений", 
                            f"{non_zero_count}",
                            delta=f"{non_zero_count/total_values*100:.1f}%"
                        )
                    
                    # Сохранение результатов
                    if st.button("💾 Сохранить матрицу в CSV"):
                        forecaster = MVPFinancialForecaster()
                        output_path = forecaster.save_matrix_predictions(
                            matrix_df, 
                            f"matrix_predictions_{len(selected_tickers)}_tickers.csv"
                        )
                        st.success(f"📄 Матрица сохранена: {output_path}")
                
                else:
                    st.error("❌ Не удалось сгенерировать матрицу прогнозов")
        
        # Анализ сохраненной матрицы
        if 'matrix_df' in st.session_state and not st.session_state.matrix_df.empty:
            matrix_df = st.session_state.matrix_df
            
            st.subheader("🔍 Детальный анализ")
            
            # Выбор тикера для анализа
            selected_ticker = st.selectbox(
                "Выберите тикер для детального анализа:",
                options=matrix_df['symbol'].tolist()
            )
            
            if selected_ticker:
                # График для выбранного тикера
                ticker_fig = self.create_ticker_analysis_plot(matrix_df, selected_ticker)
                if ticker_fig:
                    st.plotly_chart(ticker_fig, use_container_width=True)
                
                # Статистика по тикеру
                ticker_data = matrix_df[matrix_df['symbol'] == selected_ticker].iloc[0]
                days = [f"t+{d}" for d in range(21)]
                returns = [ticker_data[day] for day in days]
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Мин. доходность", f"{min(returns):.6f}")
                with col2:
                    st.metric("Макс. доходность", f"{max(returns):.6f}")
                with col3:
                    st.metric("Средняя доходность", f"{np.mean(returns):.6f}")
                with col4:
                    st.metric("Волатильность", f"{np.std(returns):.6f}")
            
            # Сравнительный анализ
            st.subheader("📊 Сравнительный анализ")
            
            comparison_tickers = st.multiselect(
                "Выберите тикеры для сравнения:",
                options=matrix_df['symbol'].tolist(),
                default=matrix_df['symbol'].tolist()[:3]
            )
            
            if len(comparison_tickers) >= 2:
                comparison_fig = self.create_comparison_plot(matrix_df, comparison_tickers)
                if comparison_fig:
                    st.plotly_chart(comparison_fig, use_container_width=True)
            
            # Топ и худшие тикеры
            st.subheader("🏆 Рейтинги тикеров")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Топ-5 по доходности t+20:**")
                top_tickers = matrix_df.nlargest(5, 't+20')[['symbol', 't+20']]
                st.dataframe(top_tickers, use_container_width=True)
            
            with col2:
                st.markdown("**Худшие 5 по доходности t+20:**")
                bottom_tickers = matrix_df.nsmallest(5, 't+20')[['symbol', 't+20']]
                st.dataframe(bottom_tickers, use_container_width=True)

def main():
    """Основная функция для запуска dashboard"""
    dashboard = FinalMatrixDashboard()
    dashboard.run_dashboard()

if __name__ == "__main__":
    main()
