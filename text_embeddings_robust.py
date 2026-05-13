import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import warnings
import sys
warnings.filterwarnings('ignore')

print("="*80)
print("ROBUST Text Embeddings - MPNet")
print("="*80)

# Safety wrapper for all operations
def safe_operation(func, error_msg, *args, **kwargs):
    """Wrapper to catch and handle errors gracefully"""
    try:
        return func(*args, **kwargs), None
    except Exception as e:
        print(f"❌ ERROR: {error_msg}")
        print(f"   Details: {str(e)}")
        return None, str(e)

# Step 1: Load data with validation
print("\n1. Loading data...")
try:
    train_df = pd.read_csv('student_resource/dataset/train.csv')
    test_df = pd.read_csv('student_resource/dataset/test.csv')
    print(f"   ✅ Train: {len(train_df)} samples")
    print(f"   ✅ Test: {len(test_df)} samples")
except Exception as e:
    print(f"❌ FATAL: Could not load data files")
    print(f"   Error: {e}")
    sys.exit(1)

# Validate required columns
required_cols = ['sample_id', 'catalog_content']
for col in required_cols:
    if col not in train_df.columns:
        print(f"❌ FATAL: Missing column '{col}' in train.csv")
        sys.exit(1)
    if col not in test_df.columns:
        print(f"❌ FATAL: Missing column '{col}' in test.csv")
        sys.exit(1)

print("   ✅ All required columns present")

# Step 2: Load model with fallback
print("\n2. Loading embedding model...")
MODEL_OPTIONS = [
    ('all-mpnet-base-v2', 768, 'MPNet (best quality, 420MB)'),
    ('all-MiniLM-L6-v2', 384, 'MiniLM (fallback, 80MB)')
]

model = None
embedding_dim = None

for model_name, dim, desc in MODEL_OPTIONS:
    print(f"   Trying {desc}...")
    try:
        model = SentenceTransformer(model_name)
        embedding_dim = dim
        print(f"   ✅ Loaded {model_name} successfully")
        print(f"   Embedding dimension: {embedding_dim}")
        break
    except Exception as e:
        print(f"   ⚠️  Failed to load {model_name}: {e}")
        continue

if model is None:
    print("❌ FATAL: Could not load any embedding model")
    sys.exit(1)

# Step 3: Prepare texts with robust cleaning
print("\n3. Preparing texts...")

def clean_text(text):
    """Clean text with safety checks"""
    if pd.isna(text):
        return ""
    if not isinstance(text, str):
        return str(text)
    return text.strip()

train_texts = [clean_text(t) for t in train_df['catalog_content']]
test_texts = [clean_text(t) for t in test_df['catalog_content']]

print(f"   ✅ Cleaned {len(train_texts)} train texts")
print(f"   ✅ Cleaned {len(test_texts)} test texts")

# Check for empty texts
train_empty = sum(1 for t in train_texts if len(t) == 0)
test_empty = sum(1 for t in test_texts if len(t) == 0)
print(f"   ⚠️  Empty texts - Train: {train_empty}, Test: {test_empty}")

# Step 4: Generate embeddings with robust batch processing
print("\n4. Generating embeddings...")

def generate_embeddings_robust(texts, batch_size=64, desc="Processing"):
    """
    Generate embeddings with extensive error handling.
    Returns embeddings array and list of failed indices.
    """
    embeddings = []
    failed_indices = []
    
    n_batches = (len(texts) + batch_size - 1) // batch_size
    
    for i in tqdm(range(0, len(texts), batch_size), desc=desc, total=n_batches):
        batch_texts = texts[i:i + batch_size]
        
        try:
            # Encode batch
            batch_emb = model.encode(
                batch_texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=batch_size
            )
            
            # Validate output shape
            if not isinstance(batch_emb, np.ndarray):
                print(f"\n⚠️  Batch {i//batch_size}: Output is not numpy array, converting...")
                batch_emb = np.array(batch_emb)
            
            if batch_emb.shape[1] != embedding_dim:
                print(f"\n❌ Batch {i//batch_size}: Wrong dimension {batch_emb.shape[1]}, expected {embedding_dim}")
                # Create zero embeddings for this batch
                batch_emb = np.zeros((len(batch_texts), embedding_dim))
                failed_indices.extend(range(i, i + len(batch_texts)))
            
            embeddings.append(batch_emb)
            
        except Exception as e:
            print(f"\n❌ Batch {i//batch_size} failed: {e}")
            print(f"   Creating zero embeddings for {len(batch_texts)} samples")
            # Create zero embeddings for failed batch
            batch_emb = np.zeros((len(batch_texts), embedding_dim))
            embeddings.append(batch_emb)
            failed_indices.extend(range(i, i + len(batch_texts)))
    
    # Combine all batches
    try:
        final_embeddings = np.vstack(embeddings)
    except Exception as e:
        print(f"\n❌ Failed to vstack embeddings: {e}")
        # Create zero matrix as ultimate fallback
        final_embeddings = np.zeros((len(texts), embedding_dim))
    
    return final_embeddings, failed_indices

# Generate train embeddings
print("\nGenerating TRAIN embeddings...")
train_embeddings, train_failed = generate_embeddings_robust(
    train_texts, 
    batch_size=64,
    desc="Train"
)

print(f"   Shape: {train_embeddings.shape}")
print(f"   Failed: {len(train_failed)} samples")
print(f"   Mean: {train_embeddings.mean():.4f}, Std: {train_embeddings.std():.4f}")

# Generate test embeddings
print("\nGenerating TEST embeddings...")
test_embeddings, test_failed = generate_embeddings_robust(
    test_texts,
    batch_size=64, 
    desc="Test"
)

print(f"   Shape: {test_embeddings.shape}")
print(f"   Failed: {len(test_failed)} samples")
print(f"   Mean: {test_embeddings.mean():.4f}, Std: {test_embeddings.std():.4f}")

# Step 5: Validate embeddings
print("\n5. Validating embeddings...")

def validate_embeddings(embeddings, name):
    """Check for common issues in embeddings"""
    issues = []
    
    # Check for NaN
    nan_count = np.isnan(embeddings).sum()
    if nan_count > 0:
        issues.append(f"Contains {nan_count} NaN values")
        print(f"   ⚠️  {name}: Replacing {nan_count} NaN values with 0")
        embeddings = np.nan_to_num(embeddings, nan=0.0)
    
    # Check for Inf
    inf_count = np.isinf(embeddings).sum()
    if inf_count > 0:
        issues.append(f"Contains {inf_count} Inf values")
        print(f"   ⚠️  {name}: Replacing {inf_count} Inf values with 0")
        embeddings = np.nan_to_num(embeddings, posinf=0.0, neginf=0.0)
    
    # Check for zero vectors
    zero_vecs = np.sum(np.sum(np.abs(embeddings), axis=1) == 0)
    if zero_vecs > 0:
        issues.append(f"Contains {zero_vecs} zero vectors")
        print(f"   ⚠️  {name}: {zero_vecs} zero vectors (expected for failed samples)")
    
    if not issues:
        print(f"   ✅ {name}: All checks passed")
    
    return embeddings

train_embeddings = validate_embeddings(train_embeddings, "Train")
test_embeddings = validate_embeddings(test_embeddings, "Test")

# Step 6: Create DataFrames with explicit types
print("\n6. Creating DataFrames...")

# Use explicit column names
embedding_cols = [f'emb_{i}' for i in range(embedding_dim)]

# Create train DataFrame
try:
    train_emb_df = pd.DataFrame(
        train_embeddings.astype(np.float32),  # Explicit float32
        columns=embedding_cols
    )
    train_emb_df.insert(0, 'sample_id', train_df['sample_id'].values)
    print(f"   ✅ Train DataFrame: {train_emb_df.shape}")
except Exception as e:
    print(f"   ❌ Failed to create train DataFrame: {e}")
    sys.exit(1)

# Create test DataFrame
try:
    test_emb_df = pd.DataFrame(
        test_embeddings.astype(np.float32),  # Explicit float32
        columns=embedding_cols
    )
    test_emb_df.insert(0, 'sample_id', test_df['sample_id'].values)
    print(f"   ✅ Test DataFrame: {test_emb_df.shape}")
except Exception as e:
    print(f"   ❌ Failed to create test DataFrame: {e}")
    sys.exit(1)

# Step 7: Save with multiple format options
print("\n7. Saving embeddings...")

# Save as CSV (most compatible)
try:
    train_emb_df.to_csv('train_embeddings.csv', index=False)
    print(f"   ✅ Saved train_embeddings.csv")
except Exception as e:
    print(f"   ❌ Failed to save train CSV: {e}")

try:
    test_emb_df.to_csv('test_embeddings.csv', index=False)
    print(f"   ✅ Saved test_embeddings.csv")
except Exception as e:
    print(f"   ❌ Failed to save test CSV: {e}")

# Also save as pickle for faster loading (optional)
try:
    train_emb_df.to_pickle('train_embeddings.pkl')
    test_emb_df.to_pickle('test_embeddings.pkl')
    print(f"   ✅ Saved pickle files (optional)")
except Exception as e:
    print(f"   ⚠️  Could not save pickle files: {e}")

# Step 8: Final validation
print("\n8. Final validation...")

# Reload and verify
try:
    verify_train = pd.read_csv('train_embeddings.csv')
    verify_test = pd.read_csv('test_embeddings.csv')
    
    assert len(verify_train) == len(train_df), "Train row count mismatch"
    assert len(verify_test) == len(test_df), "Test row count mismatch"
    assert len(verify_train.columns) == embedding_dim + 1, "Train column count mismatch"
    assert len(verify_test.columns) == embedding_dim + 1, "Test column count mismatch"
    
    print(f"   ✅ Verification passed!")
    print(f"   Train: {verify_train.shape}")
    print(f"   Test: {verify_test.shape}")
    
except Exception as e:
    print(f"   ❌ Verification failed: {e}")
    sys.exit(1)

# Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"Model: {model}")
print(f"Embedding dimension: {embedding_dim}")
print(f"Train samples: {len(train_emb_df)}")
print(f"Test samples: {len(test_emb_df)}")
print(f"Failed samples: Train={len(train_failed)}, Test={len(test_failed)}")
print(f"\nOutput files:")
print(f"  - train_embeddings.csv ({train_emb_df.shape})")
print(f"  - test_embeddings.csv ({test_emb_df.shape})")
print("\n✅ Text embedding extraction complete!")
print("="*80)