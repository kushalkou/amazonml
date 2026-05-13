import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
try:
    import catboost as cb
    HAS_CATBOOST = True
except:
    HAS_CATBOOST = False
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("FAST ENSEMBLE - 5 Fold, Top 3 Models Only")
print("="*80)

def calculate_smape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_pred = np.maximum(y_pred, 0)
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    denominator = np.maximum(denominator, 1e-10)
    return np.mean(numerator / denominator) * 100

# Load data
print("\n1. Loading features...")
train_original = pd.read_csv('student_resource/dataset/train.csv')

# Load embeddings
for emb_file in ['train_text_emb_light.csv', 'train_embeddings_ultra_v3.csv', 'train_embeddings.csv']:
    try:
        train_emb = pd.read_csv(emb_file)
        test_emb = pd.read_csv(emb_file.replace('train', 'test'))
        print(f"   ✅ Embeddings: {emb_file}")
        break
    except:
        continue

# Load features
for feat_file in ['train_features_v4.csv', 'train_features_v3.csv', 'train_features_v2.csv']:
    try:
        train_eng = pd.read_csv(feat_file)
        test_eng = pd.read_csv(feat_file.replace('train', 'test'))
        print(f"   ✅ Features: {feat_file}")
        break
    except:
        continue

# Load images
for img_file in ['train_image_features_v2.csv', 'train_image_features.csv']:
    try:
        train_img = pd.read_csv(img_file)
        test_img = pd.read_csv(img_file.replace('train', 'test'))
        print(f"   ✅ Images: {img_file}")
        break
    except:
        continue

# Merge
train_merged = train_eng.merge(train_emb, on='sample_id').merge(train_img, on='sample_id')
test_merged = test_eng.merge(test_emb, on='sample_id').merge(test_img, on='sample_id')

# Add price
train_merged = train_merged.merge(train_original[['sample_id', 'price']], on='sample_id', suffixes=('', '_orig'))
if 'price_y' in train_merged.columns:
    train_merged['price'] = train_merged['price_y']
    train_merged = train_merged.drop(['price_x', 'price_y'], axis=1, errors='ignore')

print(f"   Merged: train {train_merged.shape}, test {test_merged.shape}")

# Prepare data
feature_cols = [c for c in train_merged.columns if c not in ['sample_id', 'price'] and c in test_merged.columns]
X_train = train_merged[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
y_train = train_merged['price']
y_train_log = np.log1p(y_train)
X_test = test_merged[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
test_ids = test_merged['sample_id']

print(f"   Features: {len(feature_cols)}")

# 5-fold CV
n_folds = 5
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

oof_predictions = {}
test_predictions = {}
cv_scores = {}

print("\n" + "="*80)
print("TRAINING 3 MODELS (5-FOLD)")
print("="*80)

# Model 1: LightGBM
print("\n[1/3] LightGBM")
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 95,
    'learning_rate': 0.03,
    'feature_fraction': 0.75,
    'bagging_fraction': 0.85,
    'bagging_freq': 5,
    'max_depth': -1,
    'min_child_samples': 25,
    'reg_alpha': 0.2,
    'reg_lambda': 0.2,
    'verbose': -1,
    'random_state': 42
}

lgb_oof = np.zeros(len(X_train))
lgb_test = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train), 1):
    print(f"  Fold {fold}/{n_folds}...", end=" ", flush=True)
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]
    
    model = lgb.train(
        lgb_params,
        lgb.Dataset(X_tr, label=y_tr),
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(X_val, label=y_val)],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)]
    )
    
    lgb_oof[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)
    lgb_test += model.predict(X_test, num_iteration=model.best_iteration) / n_folds
    
    fold_smape = calculate_smape(np.expm1(y_val), np.expm1(lgb_oof[val_idx]))
    print(f"{fold_smape:.3f}%")

lgb_cv = calculate_smape(y_train, np.expm1(lgb_oof))
print(f"  → CV: {lgb_cv:.4f}%")
oof_predictions['lgb'] = lgb_oof
test_predictions['lgb'] = lgb_test
cv_scores['lgb'] = lgb_cv

# Model 2: XGBoost
print("\n[2/3] XGBoost")
xgb_params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 8,
    'learning_rate': 0.03,
    'subsample': 0.8,
    'colsample_bytree': 0.7,
    'min_child_weight': 2,
    'reg_alpha': 0.2,
    'reg_lambda': 0.2,
    'random_state': 42,
    'verbosity': 0
}

xgb_oof = np.zeros(len(X_train))
xgb_test = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train), 1):
    print(f"  Fold {fold}/{n_folds}...", end=" ", flush=True)
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]
    
    model = xgb.train(
        xgb_params,
        xgb.DMatrix(X_tr, label=y_tr),
        num_boost_round=2000,
        evals=[(xgb.DMatrix(X_val, label=y_val), 'valid')],
        early_stopping_rounds=100,
        verbose_eval=False
    )
    
    xgb_oof[val_idx] = model.predict(xgb.DMatrix(X_val))
    xgb_test += model.predict(xgb.DMatrix(X_test)) / n_folds
    
    fold_smape = calculate_smape(np.expm1(y_val), np.expm1(xgb_oof[val_idx]))
    print(f"{fold_smape:.3f}%")

xgb_cv = calculate_smape(y_train, np.expm1(xgb_oof))
print(f"  → CV: {xgb_cv:.4f}%")
oof_predictions['xgb'] = xgb_oof
test_predictions['xgb'] = xgb_test
cv_scores['xgb'] = xgb_cv

# Model 3: CatBoost (if available)
if HAS_CATBOOST:
    print("\n[3/3] CatBoost")
    cat_oof = np.zeros(len(X_train))
    cat_test = np.zeros(len(X_test))
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train), 1):
        print(f"  Fold {fold}/{n_folds}...", end=" ", flush=True)
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]
        
        model = cb.CatBoostRegressor(
            iterations=2000,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=3,
            random_seed=42,
            verbose=0,
            early_stopping_rounds=100
        )
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
        
        cat_oof[val_idx] = model.predict(X_val)
        cat_test += model.predict(X_test) / n_folds
        
        fold_smape = calculate_smape(np.expm1(y_val), np.expm1(cat_oof[val_idx]))
        print(f"{fold_smape:.3f}%")
    
    cat_cv = calculate_smape(y_train, np.expm1(cat_oof))
    print(f"  → CV: {cat_cv:.4f}%")
    oof_predictions['cat'] = cat_oof
    test_predictions['cat'] = cat_test
    cv_scores['cat'] = cat_cv
else:
    print("\n[3/3] CatBoost - SKIPPED")

# Stacking
print("\n" + "="*80)
print("STACKING")
print("="*80)

model_list = list(oof_predictions.keys())
meta_train = np.column_stack([oof_predictions[m] for m in model_list])
meta_test = np.column_stack([test_predictions[m] for m in model_list])

print(f"\nBase models:")
for m, score in sorted(cv_scores.items(), key=lambda x: x[1]):
    print(f"  {m}: {score:.4f}%")

# Ridge stacking
best_score = float('inf')
best_pred = None

for alpha in [0.5, 1.0, 2.0]:
    meta_model = Ridge(alpha=alpha, random_state=42)
    meta_model.fit(meta_train, y_train_log)
    meta_oof = meta_model.predict(meta_train)
    score = calculate_smape(y_train, np.expm1(meta_oof))
    
    if score < best_score:
        best_score = score
        best_pred = meta_model.predict(meta_test)

print(f"\n✅ Stacked CV: {best_score:.4f}%")

# Generate submission
final_predictions = np.expm1(best_pred)
final_predictions = np.nan_to_num(final_predictions, nan=10.0, posinf=1000.0, neginf=0.01)
final_predictions = np.maximum(final_predictions, 0.01)

submission_df = pd.DataFrame({'sample_id': test_ids, 'price': final_predictions})
submission_df.to_csv('test_out_FAST.csv', index=False)

print("\n" + "="*80)
print("RESULTS")
print("="*80)
print(f"CV SMAPE: {best_score:.4f}%")
print(f"Submission: test_out_FAST.csv")
print(f"Price range: ${final_predictions.min():.2f} - ${final_predictions.max():.2f}")
print("="*80)
print("\n✅ SUBMIT THIS NOW!")