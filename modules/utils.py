"""Вспомогательные функции для подготовки данных и визуализации."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from modules.config import (
    RANDOM_STATE, TEST_SIZE, TARGET, DROP_COLS
)


def load_raw_data(filepath):
    """
    Загружает сырой CSV-файл.
    Особенности: разделитель ';', десятичный разделитель ','.
    Числовые значения могут содержать пробелы как разделители тысяч.
    """
    from modules.config import INT_COLS, FLOAT_COLS, COLS_WITH_COMMA_DECIMAL, TARGET

    # Сначала читаем как строки, чтобы не потерять форматирование
    df = pd.read_csv(
        filepath,
        sep=';',
        encoding='utf-8-sig',
        dtype=str
    )

    # Удаляем пробелы из всех колонок (разделители тысяч)
    for col in df.columns:
        if col not in ('listing_id',):
            df[col] = df[col].str.replace(r'\s+', '', regex=True)

    # Конвертируем вещественные колонки (с заменой запятой на точку)
    for col in COLS_WITH_COMMA_DECIMAL + [TARGET]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].str.replace(',', '.', regex=False),
                errors='coerce'
            )

    # Конвертируем целочисленные колонки (Int64 — nullable integer)
    # При сохранении с decimal=',' числа пишутся как '2015,0', поэтому заменяем запятую
    for col in INT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].str.replace(',', '.', regex=False),
                errors='coerce'
            ).astype('Int64')

    # Вещественные без запятой
    remaining_floats = [c for c in FLOAT_COLS if c in df.columns
                        and c not in COLS_WITH_COMMA_DECIMAL]
    for col in remaining_floats:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


def split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """
    Разделяет данные на train/test.

    До разбиения:
    - удаляются точные дубликаты
    - удаляются строки с пустым значением целевой переменной

    Возвращает (train_df, test_df).
    """
    # Удаляем дубликаты (точные копии)
    df = df.drop_duplicates().reset_index(drop=True)

    # Удаляем строки с пустым TARGET
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)

    # Отделяем тест
    train, test = train_test_split(
        df, test_size=test_size, random_state=random_state
    )

    return train.reset_index(drop=True), test.reset_index(drop=True)


def save_raw_test(test_df, output_path):
    """
    Сохраняет тестовую выборку в исходном формате:
    разделитель ';', десятичный разделитель ','.
    """
    test_df.to_csv(
        output_path,
        sep=';',
        decimal=',',
        encoding='utf-8-sig',
        index=False
    )


def compute_metrics(y_true, y_pred):
    """Вычисляет R², MAE, RMSE."""
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    return {
        'R2': r2_score(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred))
    }


def format_metrics(metrics_dict):
    """Форматирует метрики в строку для сохранения."""
    return f"R2={metrics_dict['R2']}|MAE={metrics_dict['MAE']}|RMSE={metrics_dict['RMSE']}"