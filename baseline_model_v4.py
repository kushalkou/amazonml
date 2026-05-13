import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("Baseline Model v4 - Full Multimodal (Text + Images)")
print("="*80)

# Load all features
print("\nLoading all feature sets...")
train_eng = pd.read_csv('train_features_v2.csv')
test_eng = pd.read_csv('test_features_v2.csv')
print(f"Engineered features loaded: {train_eng.shape}")

train_emb = pd.read_csv('train_embeddings.csv')
test_emb = pd.read_csv('test_embeddings.csv')
print(f"Text embeddings loaded: {train_emb.shape}")

train_img = pd.read_csv('train_image_features.csv')
test_img = pd.read_csv('test_image_features.csv')
print(f"Image features loaded: {train_img.shape}")

# Merge all features
print("\nMerging all features...")
train_merged = train_eng.merge(train_emb, on='sample_id', how='left')
train_merged = train_merged.merge(train_img, on='sample_id', how='left')

test_merged = test_eng.merge(test_emb, on='sample_id', how='left')
test_merged = test_merged.merge(test_img, on='sample_id', how='left')

print(f"Final train shape: {train_merged.shape}")
print(f"Final test shape: {test_merged.shape}")

# Define features
engineered_features = [
    'ipq', 'ipq_squared', 'ipq_log',
    'text_length', 'word_count', 'avg_word_length', 'text_length_log',
    'bullet_count', 'number_count', 'uppercase_ratio', 'special_char_count',
    'weight_oz', 'volume_floz', 'weight_per_unit', 'volume_per_unit',
    'max_dimension',
    'brand_encoded', 'brand_frequency',
    'category_encoded', 'material_encoded',
    'has_discount', 'is_premium', 'is_organic'
]

embedding_features = [f'emb_{i}' for i in range(384)]
image_features = [f'img_{i}' for i in range(1280)]

feature_cols = engineered_features + embedding_features + image_features

print(f"\nTotal features: {len(feature_cols)}")
print(f"  - Engineered: {len(engineered_features)}")
print(f"  - Text embeddings: {len(embedding_features)}")
print(f"  - Image features: {len(image_features)}")

# Prepare data
X_train = train_merged[feature_cols]
y_train = train_merged['price']
y_train_log = np.log1p(y_train)

X_test = test_merged[feature_cols]
test_ids = test_merged['sample_id']

print(f"\nTarget range: ${y_train.min():.2f} to ${y_train.max():.2f}")

# SMAPE metric
def calculate_smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / denominator) * 100

# LightGBM parameters (adjusted for more features)
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 63,
    'learning_rate': 0.04,
    'feature_fraction': 0.8,  # Lower since we have many features
    'bagging_fraction': 0.85,
    'bagging_freq': 5,
    'max_depth': -1,
    'min_child_samples': 30,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'verbose': -1,
    'random_state': 42
}

# Cross validation
n_folds = 5
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

lgb_oof_predictions = np.zeros(len(X_train))
lgb_test_predictions = np.zeros(len(X_test))
lgb_feature_importance = pd.DataFrame()
lgb_cv_scores = []

print("\n" + "="*80)
print("Training LightGBM v4 - MULTIMODAL (5-fold CV)")
print("="*80)

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train), 1):
    print(f"\nFold {fold}/{n_folds}")
    
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]
    
    train_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        lgb_params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=100)
        ]
    )
    
    val_pred_log = model.predict(X_val, num_iteration=model.best_iteration)
    val_pred = np.expm1(val_pred_log)
    val_true = np.expm1(y_val)
    
    fold_smape = calculate_smape(val_true, val_pred)
    lgb_cv_scores.append(fold_smape)
    print(f"Fold {fold} SMAPE: {fold_smape:.4f}%")
    
    lgb_oof_predictions[val_idx] = val_pred_log
    
    test_pred_log = model.predict(X_test, num_iteration=model.best_iteration)
    lgb_test_predictions += test_pred_log / n_folds
    
    fold_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importance(importance_type='gain'),
        'fold': fold
    })
    lgb_feature_importance = pd.concat([lgb_feature_importance, fold_importance])

lgb_oof_pred_original = np.expm1(lgb_oof_predictions)
lgb_cv_score = calculate_smape(y_train, lgb_oof_pred_original)

print(f"\nLightGBM v4 CV SMAPE: {lgb_cv_score:.4f}%")

# XGBoost parameters
xgb_params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.7,  # Lower for many features
    'min_child_weight': 3,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': 42,
    'verbosity': 0
}

xgb_oof_predictions = np.zeros(len(X_train))
xgb_test_predictions = np.zeros(len(X_test))
xgb_cv_scores = []

print("\n" + "="*80)
print("Training XGBoost v4 - MULTIMODAL (5-fold CV)")
print("="*80)

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train), 1):
    print(f"\nFold {fold}/{n_folds}")
    
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]
    
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    evals = [(dtrain, 'train'), (dval, 'valid')]
    model = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=1000,
        evals=evals,
        early_stopping_rounds=50,
        verbose_eval=100
    )
    
    val_pred_log = model.predict(dval)
    val_pred = np.expm1(val_pred_log)
    val_true = np.expm1(y_val)
    
    fold_smape = calculate_smape(val_true, val_pred)
    xgb_cv_scores.append(fold_smape)
    print(f"Fold {fold} SMAPE: {fold_smape:.4f}%")
    
    xgb_oof_predictions[val_idx] = val_pred_log
    
    dtest = xgb.DMatrix(X_test)
    test_pred_log = model.predict(dtest)
    xgb_test_predictions += test_pred_log / n_folds

xgb_oof_pred_original = np.expm1(xgb_oof_predictions)
xgb_cv_score = calculate_smape(y_train, xgb_oof_pred_original)

print(f"\nXGBoost v4 CV SMAPE: {xgb_cv_score:.4f}%")

# Ensemble
lgb_weight = 0.45
xgb_weight = 0.55

ensemble_oof = lgb_oof_predictions * lgb_weight + xgb_oof_predictions * xgb_weight
ensemble_test = lgb_test_predictions * lgb_weight + xgb_test_predictions * xgb_weight

ensemble_oof_original = np.expm1(ensemble_oof)
ensemble_cv_score = calculate_smape(y_train, ensemble_oof_original)

print("\n" + "="*80)
print("RESULTS COMPARISON - ALL VERSIONS")
print("="*80)
print(f"v1 (18 features):                              58.89%")
print(f"v2 (18 features + 384 text embeddings):       54.99%")
print(f"v3 (23 features + 384 text embeddings):       54.37%")
print(f"v4 (23 + 384 text + 1280 image):              {ensemble_cv_score:.4f}%")
print(f"\nTotal improvement from v1: {58.89 - ensemble_cv_score:.4f} percentage points")
print(f"Improvement from v3: {54.37 - ensemble_cv_score:.4f} percentage points")

# Generate submission
final_predictions = np.expm1(ensemble_test)
final_predictions = np.maximum(final_predictions, 0.01)

submission_df = pd.DataFrame({
    'sample_id': test_ids,
    'price': final_predictions
})

submission_df.to_csv('test_out_v4.csv', index=False)

print(f"\nSubmission saved: test_out_v4.csv")
print(f"Price range: ${final_predictions.min():.2f} to ${final_predictions.max():.2f}")
print(f"Median: ${np.median(final_predictions):.2f}")

# Feature importance analysis
print("\n" + "="*80)
print("Top 30 Most Important Features (by type)")
print("="*80)

feature_importance_avg = lgb_feature_importance.groupby('feature')['importance'].mean().sort_values(ascending=False)

for i, (feat, imp) in enumerate(feature_importance_avg.head(30).items(), 1):
    if feat.startswith('img_'):
        feat_type = "Image"
    elif feat.startswith('emb_'):
        feat_type = "Text Emb"
    else:
        feat_type = "Engineered"
    print(f"  {i}. {feat}: {imp:.2f} ({feat_type})")

# Count by type in top 30
top_30 = feature_importance_avg.head(30).index
engineered_count = sum(1 for f in top_30 if not f.startswith('img_') and not f.startswith('emb_'))
text_emb_count = sum(1 for f in top_30 if f.startswith('emb_'))
image_count = sum(1 for f in top_30 if f.startswith('img_'))

print(f"\nFeature type distribution in top 30:")
print(f"  Engineered: {engineered_count}")
print(f"  Text embeddings: {text_emb_count}")
print(f"  Image features: {image_count}")

print("\n" + "="*80)
print("v4 MULTIMODAL Pipeline complete!")
print("="*80)