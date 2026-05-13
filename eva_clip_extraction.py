import os, gc, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, UnidentifiedImageError, ImageFile
import torch
from sklearn.decomposition import PCA
import warnings
from tqdm import tqdm
warnings.filterwarnings("ignore")

# Allow truncated JPEGs
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ----------------- CONFIG -----------------
IMG_DIR   = Path("images")  # Adjust to your path
TRAIN_CSV = "student_resource/dataset/train.csv"
TEST_CSV  = "student_resource/dataset/test.csv"

OUT_TRAIN = "train_evaclip_feats.csv"
OUT_TEST  = "test_evaclip_feats.csv"

# Batch sizes - tuned for different devices
BATCH_IMG = 128  # Will auto-adjust per device
BATCH_TXT = 512

# Model selection - ordered by speed/compatibility
MODEL_TRY = [
    ("ViT-B-32", "laion2b_s34b_b79k"),      # Fast, good quality
    ("ViT-B-16", "laion2b_s34b_b88k"),      # Slower, better quality
    ("RN50", "openai"),                      # Fastest fallback
]

# PCA dimensions
IMG_PCA_DIM = 256
TXT_PCA_DIM = 256

# ------------------------------------------

def get_device():
    """Auto-detect best available device with optimal settings"""
    if torch.cuda.is_available():
        device = "cuda"
        # Optimize for CUDA
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        batch_img = 128
        batch_txt = 512
        use_amp = True
        print(f"Device: CUDA - {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif torch.backends.mps.is_available():
        device = "mps"
        # MPS doesn't support all ops, use conservative settings
        batch_img = 64
        batch_txt = 256
        use_amp = False  # MPS doesn't support autocast well
        print(f"Device: MPS (Apple Silicon)")
    else:
        device = "cpu"
        batch_img = 32
        batch_txt = 128
        use_amp = False
        print(f"Device: CPU")
    
    return device, batch_img, batch_txt, use_amp

def safe_norm(x, axis=-1, eps=1e-8):
    return np.sqrt(np.maximum((x * x).sum(axis=axis), eps))

def cosine_sim(a, b, axis=-1, eps=1e-8):
    an = safe_norm(a, axis=axis, eps=eps)
    bn = safe_norm(b, axis=axis, eps=eps)
    cos = (a * b).sum(axis=axis) / np.maximum(an * bn, eps)
    return np.clip(cos, -1.0, 1.0)

def angle_deg(cosv):
    return np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))

def l2_dist(a, b, axis=-1):
    return safe_norm(a - b, axis=axis)

_BAD_IMAGES = set()

def safe_open_image(path: Path) -> Image.Image:
    """Open image safely with caching of failures"""
    try:
        img = Image.open(path)
        img = img.convert("RGB")
        return img
    except:
        _BAD_IMAGES.add(str(path))
        return Image.new("RGB", (224, 224), (0, 0, 0))

def encode_images_optimized(model, preprocess, sample_ids, device, batch_size, use_amp):
    """
    Optimized image encoding with device-specific optimizations
    Uses direct batch processing without Dataset overhead
    """
    all_embeddings = []
    all_ids = []
    
    model.eval()
    
    # Determine dtype based on device
    if device == "cuda":
        dtype = torch.float16
        model = model.half()
    else:
        dtype = torch.float32
    
    # Pre-compile preprocessing to avoid repeated overhead
    # Process in batches with progress bar
    num_batches = (len(sample_ids) + batch_size - 1) // batch_size
    
    with torch.inference_mode():
        for i in tqdm(range(0, len(sample_ids), batch_size), 
                      desc="Encoding images", total=num_batches, ncols=80):
            
            batch_ids = sample_ids[i:i+batch_size]
            
            # Load images in parallel using list comprehension (faster than loop)
            images = [safe_open_image(IMG_DIR / f"{sid}.jpg") for sid in batch_ids]
            
            # Preprocess all at once
            batch_tensor = torch.stack([preprocess(img) for img in images])
            batch_tensor = batch_tensor.to(device, dtype=dtype, non_blocking=True)
            
            # Encode with optional AMP
            if use_amp and device == "cuda":
                with torch.cuda.amp.autocast():
                    embeddings = model.encode_image(batch_tensor)
            else:
                embeddings = model.encode_image(batch_tensor)
            
            # Normalize
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
            
            # Store on CPU immediately to free GPU memory
            all_embeddings.append(embeddings.cpu().float())
            all_ids.extend(batch_ids)
            
            # Clear cache periodically
            if device == "cuda" and i % (batch_size * 10) == 0:
                torch.cuda.empty_cache()
    
    # Concatenate efficiently
    final_embeddings = torch.cat(all_embeddings, dim=0).numpy().astype(np.float32)
    
    return final_embeddings, all_ids

def encode_texts_optimized(model, tokenizer, texts, device, batch_size, use_amp):
    """Optimized text encoding with device-specific handling"""
    all_embeddings = []
    
    model.eval()
    
    # Determine dtype
    if device == "cuda":
        dtype = torch.float16
        model = model.half()
    else:
        dtype = torch.float32
    
    num_batches = (len(texts) + batch_size - 1) // batch_size
    
    with torch.inference_mode():
        for i in tqdm(range(0, len(texts), batch_size),
                      desc="Encoding texts", total=num_batches, ncols=80):
            
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            try:
                tokens = tokenizer(batch_texts)
            except Exception as e:
                print(f"\n⚠️  Tokenization error: {e}")
                # Fallback: truncate long texts
                batch_texts = [t[:200] for t in batch_texts]
                tokens = tokenizer(batch_texts)
            
            # Handle different tokenizer output formats
            if isinstance(tokens, dict):
                # Dict format (some models)
                tokens = {k: v.to(device, non_blocking=True) for k, v in tokens.items()}
                if use_amp and device == "cuda":
                    with torch.cuda.amp.autocast():
                        embeddings = model.encode_text(**tokens)
                else:
                    embeddings = model.encode_text(**tokens)
            else:
                # Tensor format (most models)
                tokens = tokens.to(device, non_blocking=True)
                if use_amp and device == "cuda":
                    with torch.cuda.amp.autocast():
                        embeddings = model.encode_text(tokens)
                else:
                    embeddings = model.encode_text(tokens)
            
            # Normalize
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
            
            # Move to CPU
            all_embeddings.append(embeddings.cpu().float())
            
            # Clear cache
            if device == "cuda" and i % (batch_size * 5) == 0:
                torch.cuda.empty_cache()
    
    final_embeddings = torch.cat(all_embeddings, dim=0).numpy().astype(np.float32)
    
    return final_embeddings

def build_cross_features(img_emb, txt_emb):
    """Build cross-modal features efficiently"""
    cos = cosine_sim(img_emb, txt_emb)
    dist = l2_dist(img_emb, txt_emb)
    ang = angle_deg(cos)
    absdiff = np.abs(img_emb - txt_emb)
    hadamard = img_emb * txt_emb
    
    return pd.DataFrame({
        "clip_cos": cos,
        "clip_l2": dist,
        "clip_angle_deg": ang,
        "clip_absdiff_mean": absdiff.mean(axis=1),
        "clip_absdiff_max": absdiff.max(axis=1),
        "clip_hadamard_mean": hadamard.mean(axis=1),
        "clip_hadamard_max": hadamard.max(axis=1),
    })

def pca_reduce(train_mat, test_mat, out_dim, prefix):
    """Fast PCA with variance reporting"""
    out_dim = min(out_dim, train_mat.shape[1])
    
    pca = PCA(n_components=out_dim, random_state=42)
    
    print(f"   PCA: {train_mat.shape[1]} → {out_dim} dims...", end='')
    tr = pca.fit_transform(train_mat)
    te = pca.transform(test_mat)
    
    variance = pca.explained_variance_ratio_.sum()
    print(f" {variance:.1%} variance retained")
    
    cols = [f"{prefix}{i}" for i in range(out_dim)]
    return pd.DataFrame(tr, columns=cols), pd.DataFrame(te, columns=cols)

def main():
    # Get optimal device settings
    device, batch_img, batch_txt, use_amp = get_device()
    
    # Load data
    print("\nLoading data...")
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    
    print(f"Train: {len(train):,} samples")
    print(f"Test:  {len(test):,} samples")
    
    # Prepare text data
    train["catalog_content"] = train["catalog_content"].fillna("")
    test["catalog_content"] = test["catalog_content"].fillna("")
    
    tr_ids = train["sample_id"].tolist()
    te_ids = test["sample_id"].tolist()
    
    # Add prefix to help model understand context
    tr_texts = ["a product: " + str(s)[:500] for s in train["catalog_content"].tolist()]  # Truncate long texts
    te_texts = ["a product: " + str(s)[:500] for s in test["catalog_content"].tolist()]
    
    last_err = None
    
    for model_name, pretrained in MODEL_TRY:
        try:
            import open_clip
            
            print(f"\n{'='*80}")
            print(f"Model: {model_name} / {pretrained}")
            print(f"{'='*80}")
            
            # Load model
            print("Loading model...")
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, 
                pretrained=pretrained,
                device=device,
                precision="fp16" if device == "cuda" else "fp32"
            )
            
            tokenizer = open_clip.get_tokenizer(model_name)
            
            print(f"Batch sizes: Images={batch_img}, Text={batch_txt}")
            print(f"AMP enabled: {use_amp}")
            
            # Encode images
            print("\n[1/4] Train Images")
            img_tr, order_tr = encode_images_optimized(
                model, preprocess, tr_ids, device, batch_img, use_amp
            )
            print(f"   ✓ Shape: {img_tr.shape}")
            
            print("\n[2/4] Test Images")
            img_te, order_te = encode_images_optimized(
                model, preprocess, te_ids, device, batch_img, use_amp
            )
            print(f"   ✓ Shape: {img_te.shape}")
            
            # Encode texts
            print("\n[3/4] Train Texts")
            txt_tr = encode_texts_optimized(
                model, tokenizer, tr_texts, device, batch_txt, use_amp
            )
            print(f"   ✓ Shape: {txt_tr.shape}")
            
            print("\n[4/4] Test Texts")
            txt_te = encode_texts_optimized(
                model, tokenizer, te_texts, device, batch_txt, use_amp
            )
            print(f"   ✓ Shape: {txt_te.shape}")
            
            # Report corrupted images
            if _BAD_IMAGES:
                print(f"\n⚠️  {len(_BAD_IMAGES)} corrupted images replaced with black placeholders")
                with open("bad_images_evaclip.txt", "w") as f:
                    f.write("\n".join(sorted(_BAD_IMAGES)))
            
            # Build cross-modal features
            print("\n[5/6] Cross-modal features")
            cross_tr = build_cross_features(img_tr, txt_tr)
            cross_te = build_cross_features(img_te, txt_te)
            print(f"   ✓ {cross_tr.shape[1]} features")
            
            # PCA
            print("\n[6/6] Dimensionality reduction")
            img_tr_pca, img_te_pca = pca_reduce(img_tr, img_te, IMG_PCA_DIM, "clip_img_")
            txt_tr_pca, txt_te_pca = pca_reduce(txt_tr, txt_te, TXT_PCA_DIM, "clip_txt_")
            
            # Combine features
            print("\nCombining features...")
            df_tr = pd.concat([
                pd.DataFrame({"sample_id": order_tr}),
                img_tr_pca,
                txt_tr_pca,
                cross_tr.reset_index(drop=True)
            ], axis=1)
            
            df_te = pd.concat([
                pd.DataFrame({"sample_id": order_te}),
                img_te_pca,
                txt_te_pca,
                cross_te.reset_index(drop=True)
            ], axis=1)
            
            # Save
            print("Saving files...")
            df_tr.to_csv(OUT_TRAIN, index=False)
            df_te.to_csv(OUT_TEST, index=False)
            
            # Summary
            print(f"\n{'='*80}")
            print("✅ SUCCESS!")
            print(f"{'='*80}")
            print(f"📁 {OUT_TRAIN}: {df_tr.shape}")
            print(f"📁 {OUT_TEST}: {df_te.shape}")
            print(f"\n📊 Feature breakdown:")
            print(f"   • Image PCA:    {IMG_PCA_DIM}")
            print(f"   • Text PCA:     {TXT_PCA_DIM}")
            print(f"   • Cross-modal:  {cross_tr.shape[1]}")
            print(f"   • Total:        {df_tr.shape[1]-1} features")
            
            # Cleanup
            del model, preprocess, tokenizer
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            elif device == "mps":
                torch.mps.empty_cache()
            
            return  # Success!
            
        except Exception as e:
            print(f"\n❌ Failed: {model_name}/{pretrained}")
            print(f"   Error: {str(e)[:200]}")
            
            last_err = e
            
            # Cleanup on error
            if device == "cuda":
                torch.cuda.empty_cache()
            elif device == "mps":
                torch.mps.empty_cache()
            gc.collect()
            
            # Continue to next model
            continue
    
    # If all models failed
    print(f"\n{'='*80}")
    print("❌ ALL MODELS FAILED")
    print(f"{'='*80}")
    if last_err:
        print(f"\nLast error: {last_err}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()