import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import warnings
import sys
warnings.filterwarnings('ignore')

print("="*80)
print("ROBUST NEURAL NETWORK MODEL")
print("="*80)

# Check device
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("✅ Using Apple Silicon GPU (MPS)\n")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("✅ Using CUDA GPU\n")
else:
    device = torch.device("cpu")
    print("✅ Using CPU\n")

# SMAPE metric
def calculate_smape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_pred = np.maximum(y_pred, 0)
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    denominator = np.maximum(denominator, 1e-10)
    return np.mean(numerator / denominator) * 100

# ---------------------------
# Custom Dataset (fixed)
# ---------------------------
class PriceDataset(Dataset):
    def __init__(self, X, y=None):
        # Ensure tensors are the right dtype
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = None if y is None else torch.as_tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


# Neural Network Architecture
# ---------------------------
# Neural Network (fixed)
# ---------------------------
class PricePredictor(nn.Module):
    def __init__(self, input_dim, hidden_dims=[512, 256, 128, 64]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# Training function
def train_model(model, train_loader, val_loader, epochs=100, lr=0.001, patience=10):
    """Train with early stopping"""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=False
    )
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch).squeeze(-1)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch).squeeze()
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, best_val_loss

# Step 1: Load data
print("1. Loading data...")

# Step 1: Load data
train_eng = pd.read_csv('train_features_v4.csv')
test_eng = pd.read_csv('test_features_v4.csv')
train_emb = pd.read_csv('train_text_emb_light.csv')
test_emb = pd.read_csv('test_text_emb_light.csv')
train_img = pd.read_csv('train_image_features_v2.csv')
test_img = pd.read_csv('test_image_features_v2.csv')

# ✅ Grab target before merge
y_train = train_eng['price'].values

# Drop price column from features to prevent KeyError
train_eng = train_eng.drop(columns=['price'])

# Merge only features
train_merged = train_eng.merge(train_emb, on='sample_id').merge(train_img, on='sample_id')
test_merged = test_eng.merge(test_emb, on='sample_id').merge(test_img, on='sample_id')

print(f"Train shape: {train_merged.shape}, Test shape: {test_merged.shape}")

# Step 2: Prepare features
print("\n2. Preparing features...")

all_cols = train_merged.columns.tolist()
feature_cols = [c for c in all_cols if c not in ['sample_id', 'price']]

X_train = train_merged[feature_cols].values
y_train_log = np.log1p(y_train)

X_test = test_merged[feature_cols].values
test_ids = test_merged['sample_id'].values

# Handle NaN/Inf
X_train = np.nan_to_num(X_train, nan=0, posinf=0, neginf=0)
X_test = np.nan_to_num(X_test, nan=0, posinf=0, neginf=0)

print(f"   Features: {len(feature_cols)}")
print(f"   X_train: {X_train.shape}")
print(f"   X_test: {X_test.shape}")

# Step 3: Standardize features (important for NN)
print("\n3. Standardizing features...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32, copy=False)
X_test_scaled  = scaler.transform(X_test).astype(np.float32,  copy=False)

# target in float32 too
y_train_log = np.log1p(y_train).astype(np.float32, copy=False)

from torch.utils.data import TensorDataset, DataLoader, SubsetRandomSampler

# shared tensors (CPU, float32)
X_full = torch.from_numpy(X_train_scaled)
y_full = torch.from_numpy(y_train_log)
full_ds = TensorDataset(X_full, y_full)

# test tensor (batched later)
X_test_t = torch.from_numpy(X_test_scaled)

print("   ✅ Features standardized")

# 5-Fold Cross Validation
from sklearn.model_selection import KFold
n_folds = 10
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)


# Step 4: Cross-validation
BATCH = 128  # good for RTX 3050 4GB; raise to 192 if comfy
fold_scores = []
oof_predictions = np.zeros(len(X_train_scaled), dtype=np.float32)
test_predictions = np.zeros(len(X_test_scaled), dtype=np.float32)

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_scaled), 1):
    
    print(f"\n  Fold {fold}/{n_folds}")
    print("  " + "-" * 70)
    try:
        # samplers avoid huge copies
        train_sampler = SubsetRandomSampler(train_idx)
        val_sampler   = SubsetRandomSampler(val_idx)

        train_loader = DataLoader(
            full_ds, batch_size=BATCH, sampler=train_sampler,
            pin_memory=(device.type == "cuda"), num_workers=0
        )
        val_loader = DataLoader(
            full_ds, batch_size=BATCH, sampler=val_sampler,
            pin_memory=(device.type == "cuda"), num_workers=0
        )

        model = PricePredictor(
            input_dim=X_full.shape[1],
            hidden_dims=[384, 192, 96, 48]  # a bit slimmer; still strong
        ).to(device)

        # train with AMP (saves VRAM, usually faster)
        scaler_amp = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}  # NEW
        best_val, patience, patience_lim = float('inf'), 0, 15

        for epoch in range(100):
            model.train()
            run_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    out = model(xb).squeeze(-1)
                    loss = criterion(out, yb)
                scaler_amp.scale(loss).backward()
                scaler_amp.step(optimizer)
                scaler_amp.update()
                run_loss += loss.item()

            # validation (batched)
            model.eval()
            val_loss = 0.0
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                for xb, yb in val_loader:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    out = model(xb).squeeze(-1)
                    val_loss += criterion(out, yb).item()
            val_loss /= max(1, len(val_loader))
            scheduler.step(val_loss)

            if val_loss + 1e-9 < best_val:
                best_val, patience = val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= patience_lim:
                    break

        # restore best
        model.load_state_dict(best_state)
        model.eval()

        # batched val predictions (no giant GPU copy)
        val_pred_chunks, val_idx_chunks = [], []
        with torch.no_grad():
            for idx_chunk in DataLoader(val_idx, batch_size=2048, shuffle=False):
                xb = X_full[idx_chunk].to(device, non_blocking=True)
                pred = model(xb).squeeze(-1).detach().cpu().numpy()
                val_pred_chunks.append(pred)
                val_idx_chunks.append(idx_chunk.numpy())
        val_pred_log = np.concatenate(val_pred_chunks, axis=0)
        val_idx_np   = np.concatenate(val_idx_chunks, axis=0)
        oof_predictions[val_idx_np] = val_pred_log

        val_true = np.expm1(y_full[val_idx_np].numpy())
        val_pred = np.expm1(val_pred_log)
        fold_smape = calculate_smape(val_true, val_pred)
        fold_scores.append(fold_smape)
        print(f"  Val Loss: {best_val:.6f}, SMAPE: {fold_smape:.4f}%")

        # batched test predictions (no giant GPU copy)
        test_fold = []
        with torch.no_grad():
            for i in range(0, X_test_t.size(0), 2048):
                xb = X_test_t[i:i+2048].to(device, non_blocking=True)
                pred = model(xb).squeeze(-1).detach().cpu().numpy()
                test_fold.append(pred)
        test_predictions += (np.concatenate(test_fold) / n_folds).astype(np.float32)

        # free up CUDA cache between folds
        if device.type == "cuda":
            torch.cuda.empty_cache()
            del model, optimizer, scheduler, scaler_amp


    except Exception as e:
        print(f"  ❌ Fold {fold} failed: {e}")
        fold_scores.append(100.0)

# Step 5: Calculate CV score
print("\n" + "="*80)
print("RESULTS")
print("="*80)

oof_pred = np.expm1(oof_predictions)
cv_score = calculate_smape(y_train, oof_pred)

print(f"\nNeural Network CV SMAPE: {cv_score:.4f}%")
print(f"\nFold scores:")
for i, score in enumerate(fold_scores, 1):
    print(f"  Fold {i}: {score:.4f}%")
print(f"  Mean: {np.mean(fold_scores):.4f}%")
print(f"  Std: {np.std(fold_scores):.4f}%")

# Step 6: Generate predictions
print("\n" + "="*80)
print("GENERATING PREDICTIONS")
print("="*80)

final_predictions = np.expm1(test_predictions)

# Safety checks
final_predictions = np.nan_to_num(final_predictions, nan=10.0, posinf=1000.0, neginf=0.01)
final_predictions = np.maximum(final_predictions, 0.01)

print(f"\nPrediction statistics:")
print(f"  Min: ${final_predictions.min():.2f}")
print(f"  Max: ${final_predictions.max():.2f}")
print(f"  Median: ${np.median(final_predictions):.2f}")
print(f"  Mean: ${np.mean(final_predictions):.2f}")

# Step 7: Save predictions
print("\n7. Saving predictions...")

# Save OOF for stacking
oof_df = pd.DataFrame({
    'sample_id': train_merged['sample_id'],
    'nn_oof_log': oof_predictions,
    'nn_oof': oof_pred
})
oof_df.to_csv('nn_oof_predictions.csv', index=False)
print("   ✅ nn_oof_predictions.csv")

# Save test predictions for stacking
test_pred_df = pd.DataFrame({
    'sample_id': test_ids,
    'nn_test_log': test_predictions,
    'nn_test': final_predictions
})
test_pred_df.to_csv('nn_test_predictions.csv', index=False)
print("   ✅ nn_test_predictions.csv")

# Save standalone submission
submission_df = pd.DataFrame({
    'sample_id': test_ids,
    'price': final_predictions
})
submission_df.to_csv('test_out_nn_v5.csv', index=False)
print("   ✅ test_out_nn_v5.csv")

print("\n✅ Neural Network model complete!")
print("="*80)