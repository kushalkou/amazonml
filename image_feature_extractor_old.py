import pandas as pd
import numpy as np
from pathlib import Path
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("Image Feature Extraction - EfficientNet-B0")
print("="*80)

# Check for MPS (Apple Silicon GPU)
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("\n✅ Using Apple Silicon GPU (MPS)")
else:
    device = torch.device("cpu")
    print("\n⚠️  Using CPU")

# Load pre-trained EfficientNet-B0
print("\nLoading EfficientNet-B0 model...")
model = models.efficientnet_b0(weights='IMAGENET1K_V1')
model = torch.nn.Sequential(*list(model.children())[:-1])
model = model.to(device)
model.eval()

print("Model loaded! Feature dimension: 1280")

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def extract_features(image_path):
    """Extract features from a single image"""
    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            features = model(img_tensor)
            features = features.squeeze().cpu().numpy()
        
        return features
    except Exception as e:
        return np.zeros(1280)

# Load datasets
train_df = pd.read_csv('student_resource/dataset/train.csv')
test_df = pd.read_csv('student_resource/dataset/test.csv')

img_dir = Path('images')

print(f"\nProcessing images...")
print(f"Train: {len(train_df)} samples")
print(f"Test: {len(test_df)} samples")

# Extract TRAIN features
print("\n" + "="*80)
print("Extracting TRAIN features...")
print("="*80)

train_features = []
train_missing = 0

for sample_id in tqdm(train_df['sample_id'], desc="Train images"):
    img_path = img_dir / f"{sample_id}.jpg"
    
    if img_path.exists():
        features = extract_features(img_path)
    else:
        features = np.zeros(1280)
        train_missing += 1
    
    train_features.append(features)

train_features = np.array(train_features)
print(f"\nTrain features shape: {train_features.shape}")
print(f"Missing images: {train_missing}/{len(train_df)} ({train_missing/len(train_df)*100:.1f}%)")

# Extract TEST features
print("\n" + "="*80)
print("Extracting TEST features...")
print("="*80)

test_features = []
test_missing = 0

for sample_id in tqdm(test_df['sample_id'], desc="Test images"):
    img_path = img_dir / f"{sample_id}.jpg"
    
    if img_path.exists():
        features = extract_features(img_path)
    else:
        features = np.zeros(1280)
        test_missing += 1
    
    test_features.append(features)

test_features = np.array(test_features)
print(f"\nTest features shape: {test_features.shape}")
print(f"Missing images: {test_missing}/{len(test_df)} ({test_missing/len(test_df)*100:.1f}%)")

# Create dataframes
print("\n" + "="*80)
print("Saving features...")
print("="*80)

img_feature_cols = [f'img_{i}' for i in range(1280)]

train_img_df = pd.DataFrame(train_features, columns=img_feature_cols)
train_img_df.insert(0, 'sample_id', train_df['sample_id'])

test_img_df = pd.DataFrame(test_features, columns=img_feature_cols)
test_img_df.insert(0, 'sample_id', test_df['sample_id'])

train_img_df.to_csv('train_image_features.csv', index=False)
test_img_df.to_csv('test_image_features.csv', index=False)

print(f"✅ train_image_features.csv: {train_img_df.shape}")
print(f"✅ test_image_features.csv: {test_img_df.shape}")

# Statistics
print("\n" + "="*80)
print("Feature Statistics")
print("="*80)
print(f"Train - Mean: {train_features[train_features.sum(axis=1) != 0].mean():.4f}")
print(f"Test - Mean: {test_features[test_features.sum(axis=1) != 0].mean():.4f}")

print("\n" + "="*80)
print("Image feature extraction complete!")
print("="*80)