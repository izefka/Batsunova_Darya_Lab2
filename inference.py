#!/usr/bin/env python3
"""
Скрипт инференса для лабораторной работы №2.

Загружает сохранённый Pipeline (предобработка + модель),
применяет к сырой тестовой выборке и сохраняет результаты.

Использование:
    python inference.py --test_path <путь_к_тестовому_csv>
"""

import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd

# Добавляем корень проекта в путь для импорта modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.config import TARGET
from modules.utils import load_raw_data, compute_metrics, format_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description='Инференс модели цены аренды квартир'
    )
    parser.add_argument(
        '--test_path',
        type=str,
        required=True,
        help='Путь к сырой тестовой выборке в формате CSV'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    test_path = args.test_path

    # Проверяем существование файла
    if not os.path.exists(test_path):
        print(f"ОШИБКА: Файл не найден: {test_path}", file=sys.stderr)
        sys.exit(1)

    test_dir = os.path.dirname(test_path)
    test_filename = os.path.splitext(os.path.basename(test_path))[0]

    # 1. Загружаем модель
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    model_path = os.path.join(model_dir, 'best_model_pipeline.joblib')

    if not os.path.exists(model_path):
        print(f"ОШИБКА: Модель не найдена: {model_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Загрузка модели: {model_path}")
    model_pipeline = joblib.load(model_path)
    print("Модель загружена успешно.")

    # 2. Загружаем тестовые данные
    print(f"Загрузка тестовых данных: {test_path}")
    test_df = load_raw_data(test_path)
    print(f"Загружено строк: {len(test_df)}")

    # Проверяем наличие целевой переменной
    has_target = TARGET in test_df.columns

    # 3. Получаем прогнозы
    print("Получение прогнозов...")
    # Модель обучена НА ВСЕХ признаках, кроме listing_id и publication_date
    # Pipeline сам обработает данные (CommaToFloat, DropColumns и т.д.)
    y_pred = model_pipeline.predict(test_df)

    # 4. Сохраняем предсказания
    test_with_pred = test_df.copy()
    test_with_pred['predict'] = np.round(y_pred, 0).astype(int)

    predicts_path = os.path.join(test_dir, f"{test_filename}_predicts.csv")
    test_with_pred.to_csv(
        predicts_path,
        sep=';',
        decimal=',',
        encoding='utf-8-sig',
        index=False
    )
    print(f"Предсказания сохранены: {predicts_path}")

    # 5. Считаем и сохраняем метрики (если есть target)
    if has_target:
        y_true = test_df[TARGET].values
        metrics = compute_metrics(y_true, y_pred)
        print(f"\nМетрики на тесте:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        metrics_str = format_metrics(metrics)
        metrics_path = os.path.join(test_dir, f"{test_filename}_metrics.txt")
        with open(metrics_path, 'w', encoding='utf-8') as f:
            f.write(metrics_str)
        print(f"Метрики сохранены: {metrics_path}")
    else:
        print(f"\nЦелевая переменная '{TARGET}' не найдена — метрики не вычислены.")
        print("Сохранены только предсказания.")

    print("\nИнференс завершён успешно.")


if __name__ == '__main__':
    main()