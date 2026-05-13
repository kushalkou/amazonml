import pandas as pd
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_percentage_error

def calculate_smape(y_true, y_pred):
    """Calculate Symmetric Mean Absolute Percentage Error"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_pred = np.maximum(y_pred, 0)
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    denominator = np.maximum(denominator, 1e-10)
    return np.mean(numerator / denominator) * 100

def find_optimal_weights(oof_predictions_dict, y_true):
    """
    Find optimal weights for blending multiple models
    
    Args:
        oof_predictions_dict: dict of {model_name: oof_predictions_array}
        y_true: true target values
    
    Returns:
        dict of optimal weights
    """
    model_names = list(oof_predictions_dict.keys())
    n_models = len(model_names)
    
    # Stack all OOF predictions
    oof_matrix = np.column_stack([oof_predictions_dict[name] for name in model_names])
    
    def objective(weights):
        """SMAPE to minimize"""
        weights = np.array(weights)
        blended = np.dot(oof_matrix, weights)
        return calculate_smape(y_true, blended)
    
    # Constraints: weights sum to 1, all non-negative
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    ]
    bounds = [(0, 1) for _ in range(n_models)]
    
    # Initial guess: equal weights
    initial_weights = np.ones(n_models) / n_models
    
    # Optimize
    result = minimize(
        objective,
        initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-9}
    )
    
    optimal_weights = dict(zip(model_names, result.x))
    optimal_score = result.fun
    
    return optimal_weights, optimal_score

# ============================================================================
# USAGE EXAMPLE
# ============================================================================

print("="*80)
print("OPTIMAL WEIGHT FINDER")
print("="*80)

# Load train data
train = pd.read_csv('student_resource/dataset/train.csv')
y_true = train['price'].values

# Load OOF predictions
oof_predictions = {}

try:
    nn_oof = pd.read_csv('nn_oof_predictions.csv')
    oof_predictions['nn'] = nn_oof['nn_oof'].values
    print("✅ Loaded NN OOF")
except:
    print("❌ NN OOF not found")

try:
    stacked_oof = pd.read_csv('stacked_oof_predictions.csv')
    oof_predictions['stacked'] = stacked_oof['stacked_oof'].values
    print("✅ Loaded Stacked OOF")
except:
    print("❌ Stacked OOF not found")

# Try loading individual model OOFs if available
for model_name in ['lgb', 'xgb', 'cat']:
    try:
        df = pd.read_csv(f'{model_name}_oof_predictions.csv')
        oof_predictions[model_name] = df[f'{model_name}_oof'].values
        print(f"✅ Loaded {model_name.upper()} OOF")
    except:
        pass

if len(oof_predictions) < 2:
    print("\n❌ Need at least 2 models for blending!")
    print("   Please generate OOF predictions first.")
    import sys; sys.exit(1)

# Calculate individual scores
print("\n" + "="*80)
print("INDIVIDUAL MODEL PERFORMANCE")
print("="*80)

for name, preds in oof_predictions.items():
    score = calculate_smape(y_true, preds)
    print(f"{name:15s}: {score:.4f}% SMAPE")

# Find optimal weights
print("\n" + "="*80)
print("OPTIMIZING WEIGHTS...")
print("="*80)

optimal_weights, optimal_score = find_optimal_weights(oof_predictions, y_true)

print("\n🎯 OPTIMAL WEIGHTS:")
for name, weight in sorted(optimal_weights.items(), key=lambda x: -x[1]):
    print(f"   {name:15s}: {weight:.4f} ({weight*100:.2f}%)")

print(f"\n📊 OPTIMAL BLEND SCORE: {optimal_score:.4f}% SMAPE")

best_individual = min([calculate_smape(y_true, preds) for preds in oof_predictions.values()])
improvement = best_individual - optimal_score
print(f"📈 IMPROVEMENT: {improvement:.4f}% over best single model")

# Save optimal weights
weights_df = pd.DataFrame([optimal_weights])
weights_df.to_csv('optimal_blend_weights.csv', index=False)
print("\n✅ Saved weights to: optimal_blend_weights.csv")

# ============================================================================
# APPLY TO TEST PREDICTIONS
# ============================================================================

print("\n" + "="*80)
print("APPLYING OPTIMAL WEIGHTS TO TEST SET")
print("="*80)

test_predictions = {}

# Load test predictions
try:
    test_predictions['nn'] = pd.read_csv('test_out_nn_v5.csv')
    print("✅ Loaded NN test predictions")
except:
    print("❌ NN test predictions not found")

try:
    test_predictions['stacked'] = pd.read_csv('test_out_stacked_v5.csv')
    print("✅ Loaded Stacked test predictions")
except:
    print("❌ Stacked test predictions not found")

# Load individual models if they were in OOF
for model_name in optimal_weights.keys():
    if model_name not in test_predictions:
        try:
            test_predictions[model_name] = pd.read_csv(f'test_out_{model_name}_backup.csv')
            print(f"✅ Loaded {model_name.upper()} test predictions")
        except:
            pass

# Create optimal blend
if len(test_predictions) >= 2:
    ref_df = list(test_predictions.values())[0]
    sample_ids = ref_df['sample_id'].values
    
    # Stack predictions
    pred_matrix = []
    for name in optimal_weights.keys():
        if name in test_predictions:
            pred_matrix.append(test_predictions[name]['price'].values)
    
    pred_matrix = np.column_stack(pred_matrix)
    
    # Apply optimal weights
    weight_vector = np.array([optimal_weights[name] for name in optimal_weights.keys() 
                              if name in test_predictions])
    
    optimal_blend = np.dot(pred_matrix, weight_vector)
    
    # Clean predictions
    optimal_blend = np.maximum(optimal_blend, 0.01)
    optimal_blend = np.nan_to_num(optimal_blend, nan=10.0)
    
    # Save
    submission = pd.DataFrame({
        'sample_id': sample_ids,
        'price': optimal_blend
    })
    
    submission.to_csv('test_out_OPTIMAL_BLEND.csv', index=False)
    print("\n✅ Saved: test_out_OPTIMAL_BLEND.csv")
    
    print(f"\n📊 Final Statistics:")
    print(f"   Mean:   ${optimal_blend.mean():.2f}")
    print(f"   Median: ${np.median(optimal_blend):.2f}")
    print(f"   Std:    ${optimal_blend.std():.2f}")
    print(f"   Min:    ${optimal_blend.min():.2f}")
    print(f"   Max:    ${optimal_blend.max():.2f}")

print("\n" + "="*80)
print("✅ OPTIMIZATION COMPLETE!")
print("="*80)