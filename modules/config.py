"""Константы и настройки для лабораторной работы №2."""

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Параметры кросс-валидации
CV_FOLDS = 5

# Целевая переменная
TARGET = 'rent_rub'
ID_COL = 'listing_id'

# Колонки по типам

# Целочисленные колонки (будут загружены как Int64 с поддержкой NaN)
INT_COLS = [
    'year_built', 'floors_total', 'floor',
    'balcony', 'photos_count', 'max_tenants',
    'metro_nearby'
]

# Вещественные колонки
FLOAT_COLS = [
    'total_area', 'kitchen_area',
    'ceiling_height', 'metro_distance_m', 'distance_to_center_km',
    'owner_rating'
]

# Все числовые колонки для моделирования
# living_area удалена из-за мультиколлинеарности с total_area (0.926 после фикса аномалий)
NUM_COLS = INT_COLS + FLOAT_COLS

CAT_COLS = [
    'district', 'house_type', 'renovation', 'furniture',
    'appliances', 'parking', 'pets_allowed', 'seller_type', 'elevator'
]

BOOLEAN_COLS = ['elevator', 'pets_allowed']  # 0/1 колонки, которые уже закодированы

# Колонки, которые не участвуют в моделировании
DROP_COLS = ['listing_id', 'publication_date', 'rooms']

# Границы для обработки аномалий
DISTANCE_CENTER_THRESHOLD = 100.0  # км — выше этого считаем что это метры
TOTAL_AREA_MAX_SANE = 200.0  # м² — выше аномалия (все >200 — лишняя цифра, см. EDA)
TOTAL_AREA_DIVISOR = 10.0  # на сколько делить подозрительные total_area

# Колонки для логирования/преобразования
COLS_WITH_COMMA_DECIMAL = [
    'total_area', 'kitchen_area',
    'ceiling_height', 'metro_distance_m', 'distance_to_center_km',
    'owner_rating'
]

# Отображение для нормализации renovation
RENOVATION_MAP = {
    'евро': 'евроремонт',
    'евро-ремонт': 'евроремонт',
    'евроремонт': 'евроремонт',
    'Евроремонт': 'евроремонт',
    'Дизайнерский': 'дизайнерский',
    'дизайнерский': 'дизайнерский',
    'косм.': 'косметический',
    'косметика': 'косметический',
    'косметический': 'косметический',
    'без ремонта': 'без ремонта',
    'Без ремонта': 'без ремонта',
    'требует ремонта': 'требует ремонта',
}

# Биннинги для групповой импутации
TOTAL_AREA_BINS = [0, 35, 50, 70, 100, 1000]
TOTAL_AREA_LABELS = ['<35', '35-50', '50-70', '70-100', '>100']

YEAR_BINS = [0, 1970, 1990, 2000, 2010, 2020, 2030]
YEAR_LABELS = ['<1970', '1970-1990', '1990-2000', '2000-2010', '2010-2020', '>2020']

# Стратегии импутации для ConditionalImputer
IMPUTE_STRATEGY = {
    'year_built': {
        'strategy': 'median', 'group_by': 'district'
    },
    'kitchen_area': {
        'strategy': 'median', 'group_by': 'total_area',
        'bins': TOTAL_AREA_BINS, 'labels': TOTAL_AREA_LABELS
    },
    'ceiling_height': {
        'strategy': 'median', 'group_by': 'year_built',
        'bins': YEAR_BINS, 'labels': YEAR_LABELS
    },
    'owner_rating': {
        'strategy': 'median', 'group_by': 'seller_type'
    },
    'metro_distance_m': {
        'strategy': 'median', 'group_by': 'district'
    },
    'parking': {
        'strategy': 'mode', 'group_by': 'year_built',
        'bins': YEAR_BINS, 'labels': YEAR_LABELS
    },
    'furniture': {
        'strategy': 'mode', 'group_by': 'renovation'
    },
    'renovation': {
        'strategy': 'mode', 'group_by': 'year_built',
        'bins': YEAR_BINS, 'labels': YEAR_LABELS
    },
    'balcony': {
        'strategy': 'median', 'group_by': 'total_area',
        'bins': TOTAL_AREA_BINS, 'labels': TOTAL_AREA_LABELS
    },
    'photos_count': {
        'strategy': 'median', 'group_by': 'seller_type'
    },
    'max_tenants': {
        'strategy': 'median', 'group_by': 'total_area',
        'bins': TOTAL_AREA_BINS, 'labels': TOTAL_AREA_LABELS
    },
    'district': {
        'strategy': 'mode'
    },
    'floor': {
        'strategy': 'median'
    },
}