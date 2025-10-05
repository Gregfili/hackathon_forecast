"""
Метрики оценки для MVP Financial Forecasting
Реализация формул оценки согласно спецификации
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from typing import Dict, List, Tuple, Optional

class MVP_EvaluationMetrics:
    """Класс для расчета метрик оценки MVP"""
    
    def __init__(self):
        self.horizons = [1, 20]  # t+1 и t+20
        
    def calculate_mae_normalized(self, y_true: np.ndarray, y_pred: np.ndarray, mae_baseline: float = None) -> float:
        """
        Расчет нормализованной MAE (Mean Absolute Error) относительно бейзлайна
        
        MAE_norm = 1 - (MAE / MAE_base)
        
        Args:
            y_true: Истинные значения доходности
            y_pred: Предсказанные значения доходности
            mae_baseline: MAE бейзлайна (если None, используется простое среднее)
            
        Returns:
            Нормализованная MAE
        """
        mae = mean_absolute_error(y_true, y_pred)
        
        # Если бейзлайн не предоставлен, используем простое среднее истинных значений
        if mae_baseline is None:
            mae_baseline = np.mean(np.abs(y_true))
        
        if mae_baseline == 0:
            return 1.0 if mae == 0 else 0.0
        
        # Нормализация относительно бейзлайна
        mae_normalized = 1 - (mae / mae_baseline)
        return mae_normalized
    
    def calculate_brier_score_normalized(self, y_true: np.ndarray, y_pred_proba: np.ndarray, brier_baseline: float = None) -> float:
        """
        Расчет нормализованного Brier Score для вероятностей роста относительно бейзлайна
        
        Brier_norm = 1 - (Brier / Brier_base)
        
        Args:
            y_true: Истинные значения доходности
            y_pred_proba: Предсказанные вероятности роста [0,1]
            brier_baseline: Brier Score бейзлайна (если None, используется 0.5)
            
        Returns:
            Нормализованный Brier Score
        """
        # Преобразуем доходность в бинарные метки (рост/падение)
        y_binary = (y_true > 0).astype(float)
        
        # Brier Score = mean((y_true - y_pred)^2)
        brier_score = np.mean((y_binary - y_pred_proba) ** 2)
        
        # Если бейзлайн не предоставлен, используем 0.5 (случайное предсказание)
        if brier_baseline is None:
            brier_baseline = 0.5
        
        if brier_baseline == 0:
            return 1.0 if brier_score == 0 else 0.0
        
        # Нормализация относительно бейзлайна
        brier_normalized = 1 - (brier_score / brier_baseline)
        return brier_normalized
    
    def calculate_directional_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Расчет Directional Accuracy (DA)
        Процент правильных предсказаний направления изменения
        
        Args:
            y_true: Истинные значения доходности
            y_pred: Предсказанные значения доходности
            
        Returns:
            Directional Accuracy в диапазоне [0, 1]
        """
        # Определяем направление изменения
        true_direction = np.sign(y_true)
        pred_direction = np.sign(y_pred)
        
        # Считаем совпадения направлений
        correct_directions = (true_direction == pred_direction).sum()
        total_predictions = len(y_true)
        
        da = correct_directions / total_predictions if total_predictions > 0 else 0.0
        return da
    
    def calculate_horizon_score(self, y_true: np.ndarray, y_pred_returns: np.ndarray, 
                               y_pred_proba: np.ndarray) -> float:
        """
        Расчет итоговой метрики для одного горизонта согласно ТЗ
        
        Score = 0.7 * MAEnorm + 0.3 * Briernorm + 0.1 * (1/DA)
        
        Args:
            y_true: Истинные значения доходности
            y_pred_returns: Предсказанные значения доходности
            y_pred_proba: Предсказанные вероятности роста
            
        Returns:
            Score для горизонта
        """
        # Расчет компонентов
        mae_norm = self.calculate_mae_normalized(y_true, y_pred_returns)
        brier_norm = self.calculate_brier_score_normalized(y_true, y_pred_proba)
        da = self.calculate_directional_accuracy(y_true, y_pred_returns)
        
        # Итоговая формула согласно ТЗ
        # Score = 0.7 * MAEnorm + 0.3 * Briernorm + 0.1 * (1/DA)
        da_inverse = 1.0 / da if da > 0 else 1.0  # Избегаем деления на ноль
        score = 0.7 * mae_norm + 0.3 * brier_norm + 0.1 * da_inverse
        
        return score
    
    def calculate_leaderboard_score(self, results: Dict) -> float:
        """
        Расчет итоговой оценки лидерборда
        Среднее итоговых метрик по горизонтам
        
        Args:
            results: Словарь с результатами по горизонтам
                    {'horizon_1': {'y_true': ..., 'y_pred_returns': ..., 'y_pred_proba': ...},
                     'horizon_20': {...}}
                    
        Returns:
            LeaderBoard Score
        """
        horizon_scores = []
        
        for horizon in self.horizons:
            horizon_key = f'horizon_{horizon}'
            
            if horizon_key in results:
                horizon_result = results[horizon_key]
                
                y_true = horizon_result['y_true']
                y_pred_returns = horizon_result['y_pred_returns']
                y_pred_proba = horizon_result['y_pred_proba']
                
                # Расчет метрики для горизонта
                score = self.calculate_horizon_score(y_true, y_pred_returns, y_pred_proba)
                horizon_scores.append(score)
                
                print(f"📊 Горизонт t+{horizon}: Score = {score:.4f}")
        
        # Среднее по горизонтам
        leaderboard_score = np.mean(horizon_scores) if horizon_scores else 0.0
        
        print(f"🏆 LeaderBoard Score: {leaderboard_score:.4f}")
        return leaderboard_score
    
    def calculate_final_score(self, leaderboard_score: float, pitch_score: float = 0.0) -> float:
        """
        Расчет итоговой оценки
        
        FinalScore = 0.8 * LeaderBoard + 0.2 * Pitch
        
        Args:
            leaderboard_score: Оценка лидерборда
            pitch_score: Оценка pitch (по умолчанию 0)
            
        Returns:
            FinalScore
        """
        final_score = 0.8 * leaderboard_score + 0.2 * pitch_score
        
        print(f"🎯 Final Score: {final_score:.4f}")
        print(f"   LeaderBoard (80%): {leaderboard_score:.4f}")
        print(f"   Pitch (20%): {pitch_score:.4f}")
        
        return final_score
    
    def evaluate_predictions(self, results: Dict) -> Dict:
        """
        Полная оценка предсказаний
        
        Args:
            results: Словарь с данными для оценки по горизонтам
            
        Returns:
            Словарь с результатами оценки
        """
        print("📈 Начинаем оценку предсказаний...")
        
        # Расчет метрик для каждого горизонта
        for horizon in self.horizons:
            horizon_key = f'horizon_{horizon}'
            
            if horizon_key in results:
                print(f"\n🔍 Оценка горизонта t+{horizon}...")
                
                horizon_data = results[horizon_key]
                y_true = horizon_data['y_true']
                y_pred_returns = horizon_data['y_pred_returns']
                y_pred_proba = horizon_data['y_pred_proba']
                
                # Расчет метрик для горизонта
                mae_norm = self.calculate_mae_normalized(y_true, y_pred_returns)
                brier_norm = self.calculate_brier_score_normalized(y_true, y_pred_proba)
                da = self.calculate_directional_accuracy(y_true, y_pred_returns)
                score = self.calculate_horizon_score(y_true, y_pred_returns, y_pred_proba)
                
                # Обновление результатов
                results[horizon_key].update({
                    'mae_norm': mae_norm,
                    'brier_norm': brier_norm,
                    'da': da,
                    'score': score
                })
                
                # Детальная информация
                print(f"   MAE (norm): {mae_norm:.4f}")
                print(f"   Brier (norm): {brier_norm:.4f}")
                print(f"   DA: {da:.4f}")
                print(f"   Score: {score:.4f}")
        
        # Расчет итоговых оценок
        leaderboard_score = self.calculate_leaderboard_score(results)
        final_score = self.calculate_final_score(leaderboard_score)
        
        results['leaderboard_score'] = leaderboard_score
        results['final_score'] = final_score
        
        return results
    
    def save_evaluation_results(self, results: Dict, filename: str = "evaluation_results.json"):
        """Сохранение результатов оценки"""
        import json
        
        # Преобразование numpy arrays в списки для JSON
        json_results = {}
        for key, value in results.items():
            if isinstance(value, dict):
                json_results[key] = {}
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, np.ndarray):
                        json_results[key][sub_key] = sub_value.tolist()
                    else:
                        json_results[key][sub_key] = sub_value
            else:
                json_results[key] = value
        
        with open(filename, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"💾 Результаты оценки сохранены: {filename}")

def main():
    """Пример использования метрик оценки"""
    
    # Создание тестовых данных
    np.random.seed(42)
    n_samples = 100
    
    # Истинные значения доходности
    y_true = np.random.normal(0, 0.02, n_samples)
    
    # Предсказанные значения доходности (с шумом)
    y_pred_returns = y_true + np.random.normal(0, 0.01, n_samples)
    
    # Предсказанные вероятности роста
    y_pred_proba = np.random.uniform(0, 1, n_samples)
    
    # Создание DataFrame
    predictions_df = pd.DataFrame({
        'r_t_plus_1': y_pred_returns,
        'R_t_plus_20': y_pred_returns * 2,  # Упрощение
        'P_t_plus_1': y_pred_proba,
        'P_t_plus_20': y_pred_proba
    })
    
    ground_truth_df = pd.DataFrame({
        'return_1': y_true,
        'return_20': y_true * 2  # Упрощение
    })
    
    # Оценка
    evaluator = MVP_EvaluationMetrics()
    results = evaluator.evaluate_predictions(predictions_df, ground_truth_df)
    
    # Сохранение результатов
    evaluator.save_evaluation_results(results)

if __name__ == "__main__":
    main()
