import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score, KFold
import joblib
from modules.config import RANDOM_STATE, CV_FOLDS, INT_COLS, IMPUTE_STRATEGY
from modules.utils import load_raw_data, split_data, save_raw_test, compute_metrics
from modules.transformers import (
    CommaToFloatTransformer, IntToFloatConverter, RenovationNormalizer,
    DistanceCenterFixer, MetroFixer, MetroNearbyCreator, TotalAreaFixer,
    RoomStudioFixer, FloorFixer, ConditionalImputer, DropColumns
)

BASE = os.path.dirname(os.path.abspath(__file__))

print("1. LOAD + SPLIT")
df = load_raw_data(os.path.join(BASE, 'data', 'raw', 'rent_v01.csv'))
train_df, test_df = split_data(df)
print(f"Train: {train_df.shape}, Test: {test_df.shape}")

interim = os.path.join(BASE, 'data', 'interim')
save_raw_test(test_df, os.path.join(interim, 'test_raw.csv'))
save_raw_test(train_df, os.path.join(interim, 'train_raw.csv'))

print("\n2. PREPROCESSING")
COLS_WITH_COMM = ['total_area','kitchen_area','ceiling_height','metro_distance_m','distance_to_center_km','owner_rating']
available_num = [c for c in [
    'year_built','floors_total','floor','total_area','kitchen_area',
    'ceiling_height','balcony','metro_distance_m','distance_to_center_km',
    'photos_count','owner_rating','max_tenants','metro_nearby'
] if c in train_df.columns or c == 'metro_nearby']
available_cat = [c for c in [
    'district','house_type','renovation','furniture','appliances','parking',
    'pets_allowed','seller_type','elevator'
] if c in train_df.columns]
available_drop = [c for c in ['listing_id','publication_date','rooms'] if c in train_df.columns]

num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                     ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
preprocessor = ColumnTransformer([
    ('num', num_pipe, available_num),
    ('cat', cat_pipe, available_cat)
])

full_pipeline = Pipeline([
    ('comma_to_float', CommaToFloatTransformer(columns=COLS_WITH_COMM)),
    ('fix_renovation', RenovationNormalizer()),
    ('fix_distance', DistanceCenterFixer()),
    ('fix_metro', MetroFixer()),
    ('add_metro_nearby', MetroNearbyCreator()),
    ('fix_total_area', TotalAreaFixer()),
    ('fix_floor', FloorFixer()),
    ('fix_rooms', RoomStudioFixer()),
    ('int_to_float', IntToFloatConverter(columns=INT_COLS)),
    ('conditional_imputer', ConditionalImputer(strategy=IMPUTE_STRATEGY)),
    ('drop_cols', DropColumns(available_drop)),
    ('preprocessor', preprocessor)
])

y_train = train_df['rent_rub'].values.astype(float)
X_train_proc = full_pipeline.fit_transform(train_df)
print(f"X_train: {X_train_proc.shape}, NaN: {np.sum(np.isnan(X_train_proc))}")

processed = os.path.join(BASE, 'data', 'processed')
np.save(os.path.join(processed, 'X_train.npy'), X_train_proc)
pd.DataFrame({'rent_rub': y_train}).to_csv(os.path.join(processed, 'y_train.csv'), index=False)

cat_encoder = full_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']
cat_feature_names = cat_encoder.get_feature_names_out(available_cat)
all_feature_names = list(available_num) + list(cat_feature_names)
with open(os.path.join(BASE, 'models', 'feature_names.json'), 'w', encoding='utf-8') as f:
    json.dump(all_feature_names, f, ensure_ascii=False, indent=2)
joblib.dump(full_pipeline, os.path.join(BASE, 'models', 'preprocessing_pipeline.joblib'))
print("Pipeline saved.", len(all_feature_names), "features")

print("\n3. CV (5-fold)")
kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
models_list = [
    ('Dummy', DummyRegressor(strategy='mean')),
    ('LinearRegression', LinearRegression()),
    ('Ridge', Ridge(alpha=1.0, random_state=RANDOM_STATE)),
    ('Lasso', Lasso(alpha=0.1, random_state=RANDOM_STATE, max_iter=10000)),
    ('DecisionTree', DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE)),
    ('kNN', KNeighborsRegressor(n_neighbors=7, weights='distance')),
]
results, trained = {}, {}
for name, model in models_list:
    scores = cross_val_score(model, X_train_proc, y_train, cv=kf, scoring='neg_mean_absolute_error')
    m = -scores
    results[name] = {'MAE_mean': m.mean(), 'MAE_std': m.std()}
    print(f"{name:20s}  MAE = {m.mean():.0f} +/- {m.std():.0f}")
    model.fit(X_train_proc, y_train)
    trained[name] = model

best_name = min(results, key=lambda k: results[k]['MAE_mean'])
print(f"\nBest: {best_name} (CV MAE = {results[best_name]['MAE_mean']:.0f})")

print("\n4. SAVE + TEST")
best_reg = trained[best_name]
full_model = Pipeline([('preprocessing', full_pipeline), ('regressor', best_reg)])
full_model.fit(train_df, y_train)
model_path = os.path.join(BASE, 'models', 'best_model_pipeline.joblib')
joblib.dump(full_model, model_path)
print("Saved:", model_path)

test_df_raw = load_raw_data(os.path.join(interim, 'test_raw.csv'))
y_test_true = test_df_raw['rent_rub'].values.astype(float)
y_test_pred = full_model.predict(test_df_raw)
tm = compute_metrics(y_test_true, y_test_pred)
print(f"Test: R2={tm['R2']:.4f}  MAE={tm['MAE']:.0f}  RMSE={tm['RMSE']:.0f}")

# для сравнения — все модели на тесте
print("\nВсе модели на тесте:")
for name, model in models_list:
    model.fit(X_train_proc, y_train)
    p = model.predict(full_pipeline.transform(test_df))
    m = compute_metrics(y_test_true, p)
    print(f"  {name:20s}  MAE={m['MAE']:.0f}  R2={m['R2']:.4f}")

print("\nALL OK")