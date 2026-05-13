import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("Text Embeddings Extraction Pipeline")
print("="*80)

# Load data
print("\nLoading data...")
train_df = pd.read_csv('student_resource/dataset/train.csv')
test_df = pd.read_csv('student_resource/dataset/test.csv')

print(f"Train samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")

# Load pre-trained sentence transformer model
print("\nLoading sentence-transformer model...")
print("Model: all-MiniLM-L6-v2 (384 dimensions, 80MB)")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Function to generate embeddings in batches
def generate_embeddings(texts, batch_size=256):
    """Generate embeddings with progress bar"""
    embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Processing batches"):
        batch_texts = texts[i:i + batch_size]
        batch_embeddings = model.encode(
            batch_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalization for better distance metrics
        )
        embeddings.append(batch_embeddings)
    
    return np.vstack(embeddings)

# Generate embeddings for training data
print("\nGenerating embeddings for training data...")
train_texts = train_df['catalog_content'].fillna('').tolist()
train_embeddings = generate_embeddings(train_texts)

print(f"Train embeddings shape: {train_embeddings.shape}")
print(f"Sample embedding (first 10 dims): {train_embeddings[0][:10]}")

# Generate embeddings for test data
print("\nGenerating embeddings for test data...")
test_texts = test_df['catalog_content'].fillna('').tolist()
test_embeddings = generate_embeddings(test_texts)

print(f"Test embeddings shape: {test_embeddings.shape}")

# Create dataframes with embeddings
print("\nCreating embedding dataframes...")

# Column names: emb_0, emb_1, ..., emb_383
embedding_cols = [f'emb_{i}' for i in range(train_embeddings.shape[1])]

train_emb_df = pd.DataFrame(
    train_embeddings,
    columns=embedding_cols
)
train_emb_df.insert(0, 'sample_id', train_df['sample_id'])

test_emb_df = pd.DataFrame(
    test_embeddings,
    columns=embedding_cols
)
test_emb_df.insert(0, 'sample_id', test_df['sample_id'])

# Save embeddings
print("\nSaving embeddings...")
train_emb_df.to_csv('train_embeddings.csv', index=False)
test_emb_df.to_csv('test_embeddings.csv', index=False)

print(f"\nSaved train_embeddings.csv: {train_emb_df.shape}")
print(f"Saved test_embeddings.csv: {test_emb_df.shape}")

# Quick statistics
print("\nEmbedding Statistics:")
print(f"Mean: {train_embeddings.mean():.4f}")
print(f"Std: {train_embeddings.std():.4f}")
print(f"Min: {train_embeddings.min():.4f}")
print(f"Max: {train_embeddings.max():.4f}")

print("\n" + "="*80)
print("Text embeddings extraction complete!")
print("="*80)
print("\nNext steps:")
print("1. Run the updated baseline_model_v2.py")
print("2. This will merge embeddings with existing features")
print("3. Expected SMAPE improvement: 8-12 percentage points")