"""Кастомные трансформеры для sklearn Pipeline."""

import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from modules.config import (
    DISTANCE_CENTER_THRESHOLD, TOTAL_AREA_MAX_SANE, TOTAL_AREA_DIVISOR,
    RENOVATION_MAP
)


class CommaToFloatTransformer(BaseEstimator, TransformerMixin):
    """Заменяет запятую на точку в числовых колонках и приводит к float."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        cols = self.columns if self.columns else X.columns
        for col in cols:
            if col in X.columns:
                X[col] = X[col].astype(str).str.replace(',', '.', regex=False)
                X[col] = pd.to_numeric(X[col], errors='coerce')
        return X


class IntToFloatConverter(BaseEstimator, TransformerMixin):
    """
    Конвертирует nullable Int64 колонки в float64,
    чтобы SimpleImputer мог с ними работать.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        cols = self.columns if self.columns else X.columns
        for col in cols:
            if col in X.columns and hasattr(X[col], 'dtype') and str(X[col].dtype) == 'Int64':
                X[col] = X[col].astype('float64')
        return X


class RenovationNormalizer(BaseEstimator, TransformerMixin):
    """Нормализует значения колонки renovation."""

    def __init__(self, column='renovation'):
        self.column = column

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.column in X.columns:
            X[self.column] = X[self.column].map(RENOVATION_MAP).fillna(X[self.column])
        return X


class DistanceCenterFixer(BaseEstimator, TransformerMixin):
    """
    Исправляет distance_to_center_km: значения > DISTANCE_CENTER_THRESHOLD
    скорее всего в метрах — делим на 1000.
    """

    def __init__(self, column='distance_to_center_km', threshold=DISTANCE_CENTER_THRESHOLD):
        self.column = column
        self.threshold = threshold

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.column in X.columns:
            mask = X[self.column] > self.threshold
            X.loc[mask, self.column] = X.loc[mask, self.column] / 1000.0
        return X


class MetroFixer(BaseEstimator, TransformerMixin):
    """
    Обрабатывает metro_distance_m: 99999 → NaN (маркер отсутствия метро).
    """

    def __init__(self, column='metro_distance_m', no_metro_val=99999.0):
        self.column = column
        self.no_metro_val = no_metro_val

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.column in X.columns:
            X.loc[X[self.column] == self.no_metro_val, self.column] = np.nan
        return X


class MetroNearbyCreator(BaseEstimator, TransformerMixin):
    """
    Создаёт бинарный признак metro_nearby:
    - 1 если metro_distance_m существует и <= 2000 м
    - 0 если метро нет (99999) или расстояние > 2000 м
    """

    def __init__(self, source_col='metro_distance_m', target_col='metro_nearby',
                 no_metro_val=99999.0, threshold=2000.0):
        self.source_col = source_col
        self.target_col = target_col
        self.no_metro_val = no_metro_val
        self.threshold = threshold

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.source_col not in X.columns:
            X[self.target_col] = 0
            return X

        # Определяем, есть ли метро в шаговой доступности
        mask_has_metro = (X[self.source_col] != self.no_metro_val) & X[self.source_col].notna()
        X[self.target_col] = 0
        X.loc[mask_has_metro & (X[self.source_col] <= self.threshold), self.target_col] = 1
        X[self.target_col] = X[self.target_col].astype('int64')
        return X


class TotalAreaFixer(BaseEstimator, TransformerMixin):
    """
    Исправляет подозрительно большие total_area: 
    если total_area > TOTAL_AREA_MAX_SANE, делим на TOTAL_AREA_DIVISOR.
    """

    def __init__(self, column='total_area', max_sane=TOTAL_AREA_MAX_SANE,
                 divisor=TOTAL_AREA_DIVISOR):
        self.column = column
        self.max_sane = max_sane
        self.divisor = divisor

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.column in X.columns:
            mask = X[self.column] > self.max_sane
            X.loc[mask, self.column] = X.loc[mask, self.column] / self.divisor
        return X


class RoomStudioFixer(BaseEstimator, TransformerMixin):
    """Заменяет 'студия' на 0 в колонке rooms и приводит к float."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if 'rooms' in X.columns:
            X['rooms'] = X['rooms'].astype(str).str.strip().str.lower()
            X['rooms'] = X['rooms'].map(lambda x: 0 if x == 'студия'
                                         else pd.to_numeric(x, errors='coerce'))
        return X


class FloorFixer(BaseEstimator, TransformerMixin):
    """
    Исправляет floor: если floor > floors_total → заменяет на NaN.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if 'floor' in X.columns and 'floors_total' in X.columns:
            mask = X['floor'].notna() & X['floors_total'].notna() & (X['floor'] > X['floors_total'])
            X.loc[mask, 'floor'] = np.nan
        return X


class ConditionalImputer(BaseEstimator, TransformerMixin):
    """
    Заполняет пропуски в колонках на основе групповых статистик,
    вычисленных на train.

    Словарь strategy имеет формат:
    {
        'target_col': {
            'strategy': 'median' | 'mode',
            'group_by': 'group_col',          # колонка для группировки
            'bins': [0, 35, 50, ...],         # опционально: бины для group_col
            'labels': ['<35', '35-50', ...],  # опционально: метки бинов
            'default': value                   # опционально: если группа не найдена
        }
    }
    """

    def __init__(self, strategy=None):
        self.strategy = strategy or {}
        self.impute_values_ = {}

    def fit(self, X, y=None):
        X = X.copy()
        for target_col, cfg in self.strategy.items():
            if target_col not in X.columns:
                continue
            group_col = cfg.get('group_by')
            if group_col is None or group_col not in X.columns:
                # Простая стратегия — глобальная медиана/мода
                if cfg['strategy'] == 'median':
                    self.impute_values_[target_col] = X[target_col].median()
                elif cfg['strategy'] == 'mode':
                    self.impute_values_[target_col] = X[target_col].mode().iloc[0] if not X[target_col].mode().empty else None
                continue

            # Группировка
            temp = X.copy()
            bins = cfg.get('bins')
            labels = cfg.get('labels')
            if bins is not None:
                temp['_group'] = pd.cut(temp[group_col], bins=bins, labels=labels)
            else:
                temp['_group'] = temp[group_col]

            # Вычисляем статистику по группам
            if cfg['strategy'] == 'median':
                stats = temp.groupby('_group', observed=False)[target_col].median()
            elif cfg['strategy'] == 'mode':
                stats = temp.groupby('_group', observed=False)[target_col].agg(
                    lambda x: x.mode().iloc[0] if not x.mode().empty else None
                )

            default = cfg.get('default')
            self.impute_values_[target_col] = {
                'stats': stats.to_dict(),
                'group_col': group_col,
                'bins': bins,
                'labels': labels,
                'default': default,
                'strategy': cfg['strategy']
            }
        return self

    def transform(self, X):
        X = X.copy()
        for target_col, impute_info in self.impute_values_.items():
            if target_col not in X.columns:
                continue
            if isinstance(impute_info, dict) and 'stats' in impute_info:
                # Групповая импутация
                stats = impute_info['stats']
                group_col = impute_info['group_col']
                bins = impute_info['bins']
                labels = impute_info['labels']
                default = impute_info.get('default')

                if group_col not in X.columns:
                    continue

                if bins is not None:
                    groups = pd.cut(X[group_col], bins=bins, labels=labels)
                else:
                    groups = X[group_col]

                for val in stats:
                    mask = (groups == val) & X[target_col].isna()
                    X.loc[mask, target_col] = stats[val]

                # Для групп, которых нет в stats
                if default is not None:
                    X[target_col] = X[target_col].fillna(default)
            else:
                # Глобальная импутация
                X[target_col] = X[target_col].fillna(impute_info)
        return X


class DropColumns(BaseEstimator, TransformerMixin):
    """Удаляет указанные колонки."""

    def __init__(self, columns_to_drop):
        self.columns_to_drop = columns_to_drop

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        cols_to_drop = [c for c in self.columns_to_drop if c in X.columns]
        return X.drop(columns=cols_to_drop)


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Выбирает указанные колонки."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        cols = [c for c in self.columns if c in X.columns]
        return X[cols]


class DataFrameTransformer(BaseEstimator, TransformerMixin):
    """
    Оборачивает любой трансформер, чтобы на выходе был DataFrame 
    с сохранёнными именами колонок.
    """

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None):
        self.transformer.fit(X, y)
        return self

    def transform(self, X):
        result = self.transformer.transform(X)
        if isinstance(result, np.ndarray):
            return pd.DataFrame(result, index=X.index, columns=X.columns)
        return result