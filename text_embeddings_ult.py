"""
TEXT EMBEDDINGS - LIGHT ULTIMATE VERSION (FINAL)
------------------------------------------------
• 2-Model Ensemble (GTE-Large + E5-Large)
• Long-text chunking + Structured metadata
• Auto GPU/CPU fallback + trust_remote_code fix
Expected SMAPE: ≈29-33 %
"""

import pandas as pd
import numpy as np
import re
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch, warnings, gc
warnings.filterwarnings("ignore")

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
torch.set_grad_enabled(False)

print("="*80)
print("TEXT EMBEDDINGS - LIGHT ULTIMATE VERSION (FINAL)")
print("="*80)

# =====================================================================
# CLEANING + METADATA EXTRACTION
# =====================================================================

def advanced_clean_text(text):
    if pd.isna(text): return ""
    text = str(text).lower()
    text = re.sub(r'(\d+\.?\d*)\s*oz', r'\1ounce', text)
    text = re.sub(r'(\d+\.?\d*)\s*lb', r'\1pound', text)
    text = re.sub(r'(\d+\.?\d*)\s*ml', r'\1milliliter', text)
    text = re.sub(r'(\d+\.?\d*)\s*g(?!\w)', r'\1gram', text)
    text = re.sub(r'(\d+\.?\d*)\s*kg', r'\1kilogram', text)
    text = re.sub(r'(\d+\.?\d*)\s*l(?!\w)', r'\1liter', text)
    text = re.sub(r'[^a-z0-9.%/,\- ]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_structured_metadata(text):
    if pd.isna(text):
        return {'pack_qty':1,'has_premium':0,'has_organic':0,'price_category':'unknown'}
    t = text.lower()
    pack_qty = 1
    for p in [r'pack\s*of\s*(\d+)', r'(\d+)\s*(?:pack|pcs|count|piece|ct|x)']:
        m = re.search(p, t)
        if m:
            pack_qty = int(m.group(1))
            if 1 <= pack_qty <= 500: break
    has_premium = int(bool(re.search(r'premium|deluxe|luxury|professional|gourmet', t)))
    has_organic = int(bool(re.search(r'organic|natural|eco|green|sustainable', t)))
    if has_premium or has_organic: cat = 'high'
    elif pack_qty > 12: cat = 'bulk'
    elif pack_qty == 1: cat = 'single'
    else: cat = 'medium'
    return {'pack_qty':pack_qty,'has_premium':has_premium,'has_organic':has_organic,'price_category':cat}

def create_ultimate_text(row):
    base = advanced_clean_text(row["catalog_content"])
    meta = extract_structured_metadata(row["catalog_content"])
    tokens=[]
    if meta['pack_qty']==1: tokens.append("single_unit")
    elif meta['pack_qty']<=6: tokens.append("small_pack")
    elif meta['pack_qty']<=24: tokens.append("medium_pack")
    else: tokens.append("bulk_pack")
    if meta['has_premium']: tokens.append("premium_quality")
    if meta['has_organic']: tokens.append("organic_natural")
    tokens.append(f"category_{meta['price_category']}")
    meta_str = f"Pack: {meta['pack_qty']}"
    return " ".join(tokens) + " | " + meta_str + " | Text: " + base

# =====================================================================
# CHUNKING & ENCODING
# =====================================================================

def chunk_text(text, max_words=256):
    words = text.split()
    if len(words) <= max_words:
        yield text
    else:
        for i in range(0, len(words), max_words):
            yield " ".join(words[i:i+max_words])

def encode_long_texts_batched(model, texts, batch_size=16, max_words=256):
    """
    Batches *all* chunks across docs → single encode() call stream (GPU),
    then averages chunks back per doc. Much faster than per-doc loops.
    """
    # Build flat list of (doc_id, chunk_text)
    doc_ids = []
    chunks = []
    for i, t in enumerate(texts):
        for ch in chunk_text(t, max_words=max_words):
            doc_ids.append(i)
            chunks.append(ch)

    # Encode all chunks in big batches on GPU
    embs = model.encode(
        chunks,
        batch_size=batch_size,
        convert_to_tensor=True,       # keep on GPU during encode
        normalize_embeddings=True,
        show_progress_bar=True
    )
    # Move once to CPU numpy
    embs = embs.float().cpu().numpy()   # [num_chunks, d]

    # Aggregate: mean over chunks per doc (vectorized)
    n_docs = len(texts)
    d = embs.shape[1]
    sums = np.zeros((n_docs, d), dtype=np.float32)
    counts = np.zeros(n_docs, dtype=np.int32)

    doc_ids = np.asarray(doc_ids, dtype=np.int32)
    np.add.at(sums, doc_ids, embs.astype(np.float32))
    np.add.at(counts, doc_ids, 1)
    sums /= counts[:, None]

    return sums


# =====================================================================
# ENSEMBLE CREATION
# =====================================================================

def create_light_embeddings(texts):
    # Auto device fallback
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    all_embeddings = []

    try:
        # Model 1: GTE-Large
        print("\n--- Model 1: GTE-Large ---")
        model1 = SentenceTransformer("Alibaba-NLP/gte-large-en-v1.5",
                                     device=device, trust_remote_code=True)
        model1.max_seq_length = 256      # cap length → fewer tokens → faster
        try:
            model1._first_module().auto_model.half()   # FP16 on CUDA
        except Exception:
            pass
        emb1 = encode_long_texts_batched(model1, texts, batch_size=32)
        del model1; torch.cuda.empty_cache(); gc.collect()

        # Model 2: E5-Large
        print("\n--- Model 2: E5-Large ---")
        model2 = SentenceTransformer("intfloat/e5-large-v2",
                                     device=device, trust_remote_code=True)
        model2.max_seq_length = 256      # cap length → fewer tokens → faster
        try:
            model2._first_module().auto_model.half()   # FP16 on CUDA
        except Exception:
            pass
        e5_texts = ["query: "+t for t in texts]
        emb2 = encode_long_texts_batched(model2, e5_texts, batch_size=32)
        del model2; torch.cuda.empty_cache(); gc.collect()

        all_embeddings = np.concatenate([emb1, emb2], axis=1)
        print(f"✅ Final embeddings shape: {all_embeddings.shape}")

    except RuntimeError as e:
        print(f"\n⚠ GPU OOM detected: {e}\nFalling back to CPU…")
        torch.cuda.empty_cache()
        device = "cpu"
        return create_light_embeddings_cpu(texts)

    return all_embeddings

def create_light_embeddings_cpu(texts):
    """CPU fallback (slower but memory-safe)"""
    model1 = SentenceTransformer("Alibaba-NLP/gte-large-en-v1.5",
                                 device="cpu", trust_remote_code=True)
    emb1 = encode_long_texts_batched(model1, texts, batch_size=8)
    model2 = SentenceTransformer("intfloat/e5-large-v2",
                                 device="cpu", trust_remote_code=True)
    e5_texts = ["query: "+t for t in texts]
    emb2 = encode_long_texts_batched(model2, e5_texts, batch_size=8)
    del model1, model2; gc.collect()
    embs = np.concatenate([emb1, emb2], axis=1)
    print(f"✅ CPU embeddings shape: {embs.shape}")
    return embs

# =====================================================================
# MAIN EXECUTION
# =====================================================================

if __name__ == "__main__":
    print("\n📂 Loading data...")
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    train["catalog_content"] = train["catalog_content"].fillna("")
    test["catalog_content"] = test["catalog_content"].fillna("")

    print("\n🧩 Creating ultimate text...")
    train["ultimate_text"] = train.apply(create_ultimate_text, axis=1)
    test["ultimate_text"] = test.apply(create_ultimate_text, axis=1)

    print("\n⚙ Generating embeddings (this may take ~20–40 min)...")
    train_emb = create_light_embeddings(train["ultimate_text"].tolist())
    test_emb = create_light_embeddings(test["ultimate_text"].tolist())

    train_emb = train_emb.astype(np.float16)
    test_emb = test_emb.astype(np.float16)

    emb_cols = [f"text_emb_{i}" for i in range(train_emb.shape[1])]
    train_emb_df = pd.DataFrame(train_emb, columns=emb_cols)
    test_emb_df = pd.DataFrame(test_emb, columns=emb_cols)

    train_final = pd.concat([train[["sample_id", "price"]].reset_index(drop=True), train_emb_df], axis=1)
    test_final = pd.concat([test[["sample_id"]].reset_index(drop=True), test_emb_df], axis=1)

    train_final.to_csv("train_text_emb_light.csv", index=False)
    test_final.to_csv("test_text_emb_light.csv", index=False)

    print(f"\n✅ train_text_emb_light.csv: {train_final.shape}")
    print(f"✅ test_text_emb_light.csv: {test_final.shape}")
    print("\n🏁 Done! Light Ultimate embeddings created successfully. 🚀")