import pandas as pd
import numpy as np
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

print("Advanced Feature Engineering v2 - Improved")
print("="*80)

# Load data
train_df = pd.read_csv('student_resource/dataset/train.csv')
test_df = pd.read_csv('student_resource/dataset/test.csv')

print(f"\nTrain samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")

# ============================================================================
# 1. IMPROVED BRAND EXTRACTION
# ============================================================================
print("\n" + "="*80)
print("1. IMPROVED BRAND EXTRACTION")
print("="*80)

# Expanded brand list (exclude generic descriptors)
KNOWN_BRANDS = {
    # Tech brands
    'apple', 'samsung', 'sony', 'lg', 'panasonic', 'canon', 'nikon', 'dell', 
    'hp', 'lenovo', 'asus', 'acer', 'microsoft', 'logitech', 'philips',
    
    # Food & Beverage
    'nestle', 'kraft', 'heinz', 'kellogs', 'general mills', 'pepsi', 'coca cola',
    'starbucks', 'folgers', 'maxwell house', 'lipton', 'twinings', 'tetley',
    'hershey', 'mars', 'cadbury', 'lindt', 'ferrero', 'toblerone',
    
    # Personal care
    'loreal', 'olay', 'neutrogena', 'dove', 'nivea', 'garnier', 'pantene',
    'head shoulders', 'gillette', 'oral b', 'colgate', 'listerine',
    
    # Household
    'tide', 'downy', 'bounce', 'gain', 'lysol', 'clorox', 'windex', 'pledge',
    'bounty', 'charmin', 'kleenex', 'scott', 'cottonelle',
    
    # Baby products
    'pampers', 'huggies', 'gerber', 'similac', 'enfamil', 'johnson',
    
    # Pet products
    'purina', 'pedigree', 'iams', 'blue buffalo', 'royal canin',
    
    # Sports & Outdoor
    'nike', 'adidas', 'under armour', 'puma', 'reebok', 'coleman', 'igloo',
    
    # Other common brands
    'amazon', 'kirkland', 'great value', 'equate', 'member mark'
}

# Generic descriptors to exclude
GENERIC_TERMS = {
    'premium', 'organic', 'natural', 'fresh', 'pure', 'classic', 'original',
    'choice', 'select', 'value', 'best', 'top', 'super', 'ultra', 'mega',
    'basic', 'standard', 'deluxe', 'professional', 'commercial', 'item'
}

def extract_brand_improved(text):
    """Extract brand with better logic"""
    if pd.isna(text):
        return 'unknown'
    
    text_lower = text.lower()
    
    # Remove "Item Name:" prefix
    text_clean = re.sub(r'^item name:\s*', '', text_lower, flags=re.IGNORECASE)
    
    # Check known brands (multi-word first)
    for brand in sorted(KNOWN_BRANDS, key=len, reverse=True):
        if brand in text_clean:
            return brand.title()
    
    # Extract first 1-2 capitalized words (if not generic)
    words = text.split()
    candidates = []
    for i, word in enumerate(words[:5]):  # Check first 5 words
        if word[0].isupper() and len(word) > 2:
            word_lower = word.lower()
            if word_lower not in GENERIC_TERMS and not word_lower.isdigit():
                candidates.append(word)
                if len(candidates) == 2:
                    break
    
    if candidates:
        brand = ' '.join(candidates)
        return brand if brand.lower() not in GENERIC_TERMS else 'unknown'
    
    return 'unknown'

print("Extracting brands with improved logic...")
train_df['brand'] = train_df['catalog_content'].apply(extract_brand_improved)
test_df['brand'] = test_df['catalog_content'].apply(extract_brand_improved)

# Group rare brands
brand_counts = train_df['brand'].value_counts()
rare_brands = brand_counts[brand_counts < 5].index  # Brands with < 5 products
train_df['brand'] = train_df['brand'].apply(lambda x: 'other' if x in rare_brands else x)
test_df['brand'] = test_df['brand'].apply(lambda x: 'other' if x in rare_brands else x)

print(f"Unique brands after grouping: {train_df['brand'].nunique()}")
print(f"Top 10 brands:")
print(train_df['brand'].value_counts().head(10))

# Brand frequency feature (how common is this brand?)
brand_freq = train_df['brand'].value_counts().to_dict()
train_df['brand_frequency'] = train_df['brand'].map(brand_freq)
test_df['brand_frequency'] = test_df['brand'].map(brand_freq).fillna(1)

# ============================================================================
# 2. IMPROVED IPQ EXTRACTION
# ============================================================================
print("\n" + "="*80)
print("2. IMPROVED IPQ EXTRACTION")
print("="*80)

def extract_ipq_improved(text):
    """Extract Item Pack Quantity with better validation"""
    if pd.isna(text):
        return 1
    
    text_lower = text.lower()
    
    # Pattern 1: "pack of X" or "X pack"
    patterns = [
        r'pack of (\d+)',
        r'(\d+)\s*pack',
        r'(\d+)\s*ct',
        r'(\d+)\s*count',
        r'(\d+)\s*piece',
        r'(\d+)\s*pcs'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            quantity = int(match.group(1))
            # Validate: reasonable pack sizes
            if 1 <= quantity <= 500:
                return quantity
    
    return 1

train_df['ipq'] = train_df['catalog_content'].apply(extract_ipq_improved)
test_df['ipq'] = test_df['catalog_content'].apply(extract_ipq_improved)

print(f"IPQ stats: min={train_df['ipq'].min()}, max={train_df['ipq'].max()}, median={train_df['ipq'].median()}")

# ============================================================================
# 3. MATERIAL EXTRACTION
# ============================================================================
print("\n" + "="*80)
print("3. MATERIAL EXTRACTION")
print("="*80)

MATERIALS = {
    'plastic': ['plastic', 'polypropylene', 'polyethylene', 'pvc'],
    'metal': ['metal', 'steel', 'aluminum', 'brass', 'copper', 'iron'],
    'wood': ['wood', 'wooden', 'bamboo', 'oak', 'pine'],
    'glass': ['glass', 'crystal'],
    'fabric': ['cotton', 'polyester', 'nylon', 'fabric', 'cloth'],
    'leather': ['leather', 'suede'],
    'ceramic': ['ceramic', 'porcelain'],
    'paper': ['paper', 'cardboard']
}

def extract_material(text):
    """Extract primary material"""
    if pd.isna(text):
        return 'unknown'
    
    text_lower = text.lower()
    
    for material, keywords in MATERIALS.items():
        for keyword in keywords:
            if keyword in text_lower:
                return material
    
    return 'unknown'

train_df['material'] = train_df['catalog_content'].apply(extract_material)
test_df['material'] = test_df['catalog_content'].apply(extract_material)

print(f"Material distribution:")
print(train_df['material'].value_counts())

# ============================================================================
# 4. SIZE/DIMENSION EXTRACTION
# ============================================================================
print("\n" + "="*80)
print("4. SIZE/DIMENSION EXTRACTION")
print("="*80)

def extract_dimensions(text):
    """Extract dimensions (inches, cm, etc.)"""
    if pd.isna(text):
        return 0
    
    # Look for patterns like "12 inch", "30cm", "5.5 inches"
    patterns = [
        r'(\d+\.?\d*)\s*(?:inch|inches|in)',
        r'(\d+\.?\d*)\s*(?:cm|centimeter)',
        r'(\d+\.?\d*)\s*(?:ft|feet|foot)'
    ]
    
    dimensions = []
    for pattern in patterns:
        matches = re.findall(pattern, text.lower())
        dimensions.extend([float(m) for m in matches])
    
    # Return max dimension as a proxy for size
    return max(dimensions) if dimensions else 0

train_df['max_dimension'] = train_df['catalog_content'].apply(extract_dimensions)
test_df['max_dimension'] = test_df['catalog_content'].apply(extract_dimensions)

print(f"Products with dimensions: {(train_df['max_dimension'] > 0).sum()} ({(train_df['max_dimension'] > 0).sum()/len(train_df)*100:.1f}%)")

# ============================================================================
# 5. TEXT FEATURES (SAME AS BEFORE)
# ============================================================================
print("\n" + "="*80)
print("5. TEXT FEATURES")
print("="*80)

for df in [train_df, test_df]:
    df['text_length'] = df['catalog_content'].fillna('').str.len()
    df['word_count'] = df['catalog_content'].fillna('').str.split().str.len()
    df['avg_word_length'] = df['text_length'] / (df['word_count'] + 1)
    df['bullet_count'] = df['catalog_content'].fillna('').str.count('•|○|●|■')
    df['number_count'] = df['catalog_content'].fillna('').str.count(r'\d')
    df['uppercase_ratio'] = df['catalog_content'].fillna('').apply(
        lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1)
    )
    df['special_char_count'] = df['catalog_content'].fillna('').apply(
        lambda x: sum(1 for c in x if not c.isalnum() and not c.isspace())
    )
    
    # Log transforms
    df['text_length_log'] = np.log1p(df['text_length'])
    df['ipq_log'] = np.log1p(df['ipq'])
    df['ipq_squared'] = df['ipq'] ** 2

print("Text features created")

# ============================================================================
# 6. WEIGHT/VOLUME EXTRACTION (SAME AS BEFORE)
# ============================================================================
print("\n" + "="*80)
print("6. WEIGHT/VOLUME EXTRACTION")
print("="*80)

def extract_weight_oz(text):
    """Extract weight in ounces"""
    if pd.isna(text):
        return 0
    
    text_lower = text.lower()
    
    # Patterns for weight
    patterns = {
        'oz': (r'(\d+\.?\d*)\s*(?:oz|ounce)', 1),
        'lb': (r'(\d+\.?\d*)\s*(?:lb|pound)', 16),
        'g': (r'(\d+\.?\d*)\s*(?:g|gram)(?!al)', 0.035274),
        'kg': (r'(\d+\.?\d*)\s*(?:kg|kilogram)', 35.274)
    }
    
    for unit, (pattern, conversion) in patterns.items():
        match = re.search(pattern, text_lower)
        if match:
            weight = float(match.group(1)) * conversion
            if weight < 10000:  # Reasonable weight limit
                return weight
    
    return 0

def extract_volume_floz(text):
    """Extract volume in fluid ounces"""
    if pd.isna(text):
        return 0
    
    text_lower = text.lower()
    
    patterns = {
        'floz': (r'(\d+\.?\d*)\s*(?:fl oz|fluid ounce)', 1),
        'ml': (r'(\d+\.?\d*)\s*(?:ml|milliliter)', 0.033814),
        'l': (r'(\d+\.?\d*)\s*(?:l|liter)(?!b)', 33.814),
        'gal': (r'(\d+\.?\d*)\s*(?:gal|gallon)', 128)
    }
    
    for unit, (pattern, conversion) in patterns.items():
        match = re.search(pattern, text_lower)
        if match:
            volume = float(match.group(1)) * conversion
            if volume < 10000:
                return volume
    
    return 0

train_df['weight_oz'] = train_df['catalog_content'].apply(extract_weight_oz)
test_df['weight_oz'] = test_df['catalog_content'].apply(extract_weight_oz)

train_df['volume_floz'] = train_df['catalog_content'].apply(extract_volume_floz)
test_df['volume_floz'] = test_df['catalog_content'].apply(extract_volume_floz)

# Per-unit calculations
train_df['weight_per_unit'] = train_df['weight_oz'] / (train_df['ipq'] + 1)
test_df['weight_per_unit'] = test_df['weight_oz'] / (test_df['ipq'] + 1)

train_df['volume_per_unit'] = train_df['volume_floz'] / (train_df['ipq'] + 1)
test_df['volume_per_unit'] = test_df['volume_floz'] / (test_df['ipq'] + 1)

print(f"Weight available: {(train_df['weight_oz'] > 0).sum()} products")
print(f"Volume available: {(train_df['volume_floz'] > 0).sum()} products")

# ============================================================================
# 7. CATEGORY CLASSIFICATION (IMPROVED)
# ============================================================================
print("\n" + "="*80)
print("7. IMPROVED CATEGORY CLASSIFICATION")
print("="*80)

def classify_category_improved(text):
    """Classify product category with better keywords"""
    if pd.isna(text):
        return 'other'
    
    text_lower = text.lower()
    
    categories = {
        'food': ['food', 'snack', 'cereal', 'pasta', 'sauce', 'soup', 'meal', 
                 'candy', 'chocolate', 'cookie', 'cracker', 'chip', 'nuts',
                 'coffee', 'tea', 'drink', 'beverage', 'juice', 'soda', 'water'],
        'electronics': ['electronic', 'phone', 'tablet', 'laptop', 'computer', 'camera',
                       'tv', 'monitor', 'speaker', 'headphone', 'charger', 'cable', 'battery'],
        'health': ['vitamin', 'supplement', 'medicine', 'pill', 'capsule', 'tablet',
                   'protein', 'health', 'wellness', 'pain relief', 'first aid'],
        'beauty': ['makeup', 'cosmetic', 'lipstick', 'mascara', 'foundation', 'lotion',
                   'cream', 'serum', 'shampoo', 'conditioner', 'soap', 'perfume', 'fragrance'],
        'home': ['furniture', 'decor', 'kitchen', 'bedding', 'towel', 'curtain',
                 'lamp', 'pillow', 'blanket', 'sheet', 'storage', 'organizer'],
        'baby': ['baby', 'infant', 'toddler', 'diaper', 'wipes', 'formula',
                 'bottle', 'pacifier', 'stroller', 'car seat'],
        'pet': ['dog', 'cat', 'pet', 'puppy', 'kitten', 'animal', 'bird', 'fish'],
        'sports': ['sport', 'fitness', 'gym', 'exercise', 'yoga', 'athletic',
                   'outdoor', 'camping', 'hiking', 'bike', 'ball'],
        'toys': ['toy', 'game', 'puzzle', 'doll', 'action figure', 'lego', 'play'],
        'automotive': ['car', 'auto', 'vehicle', 'motor', 'tire', 'oil', 'filter']
    }
    
    for category, keywords in categories.items():
        if any(keyword in text_lower for keyword in keywords):
            return category
    
    return 'other'

train_df['category'] = train_df['catalog_content'].apply(classify_category_improved)
test_df['category'] = test_df['catalog_content'].apply(classify_category_improved)

print(f"Category distribution:")
print(train_df['category'].value_counts())

# ============================================================================
# 8. ADDITIONAL FEATURES
# ============================================================================
print("\n" + "="*80)
print("8. ADDITIONAL FEATURES")
print("="*80)

# Discount indicator
train_df['has_discount'] = train_df['catalog_content'].fillna('').str.contains(
    'discount|sale|off|save|deal|promo', case=False, regex=True
).astype(int)
test_df['has_discount'] = test_df['catalog_content'].fillna('').str.contains(
    'discount|sale|off|save|deal|promo', case=False, regex=True
).astype(int)

# Quality indicators
train_df['is_premium'] = train_df['catalog_content'].fillna('').str.contains(
    'premium|deluxe|professional|gourmet|luxury', case=False, regex=True
).astype(int)
test_df['is_premium'] = test_df['catalog_content'].fillna('').str.contains(
    'premium|deluxe|professional|gourmet|luxury', case=False, regex=True
).astype(int)

# Organic/natural indicators
train_df['is_organic'] = train_df['catalog_content'].fillna('').str.contains(
    'organic|natural|eco|green|sustainable', case=False, regex=True
).astype(int)
test_df['is_organic'] = test_df['catalog_content'].fillna('').str.contains(
    'organic|natural|eco|green|sustainable', case=False, regex=True
).astype(int)

print("Additional features created")

# ============================================================================
# 9. ENCODE CATEGORICAL FEATURES
# ============================================================================
print("\n" + "="*80)
print("9. ENCODING CATEGORICAL FEATURES")
print("="*80)

from sklearn.preprocessing import LabelEncoder

# Encode brand
le_brand = LabelEncoder()
train_df['brand_encoded'] = le_brand.fit_transform(train_df['brand'])
brand_mapping = dict(zip(le_brand.classes_, le_brand.transform(le_brand.classes_)))
test_df['brand_encoded'] = test_df['brand'].map(brand_mapping).fillna(-1).astype(int)

# Encode category
le_category = LabelEncoder()
train_df['category_encoded'] = le_category.fit_transform(train_df['category'])
category_mapping = dict(zip(le_category.classes_, le_category.transform(le_category.classes_)))
test_df['category_encoded'] = test_df['category'].map(category_mapping).fillna(-1).astype(int)

# Encode material
le_material = LabelEncoder()
train_df['material_encoded'] = le_material.fit_transform(train_df['material'])
material_mapping = dict(zip(le_material.classes_, le_material.transform(le_material.classes_)))
test_df['material_encoded'] = test_df['material'].map(material_mapping).fillna(-1).astype(int)

print(f"Encoded features: brand ({len(le_brand.classes_)} unique), "
      f"category ({len(le_category.classes_)} unique), "
      f"material ({len(le_material.classes_)} unique)")

# ============================================================================
# 10. SAVE FEATURES
# ============================================================================
print("\n" + "="*80)
print("10. SAVING IMPROVED FEATURES")
print("="*80)

# Interaction features for train
df['weight_times_ipq'] = df['weight_oz'] * df['ipq']
df['price_per_weight'] = df['weight_oz'] / (df['ipq'] + 1)
df['complexity_score'] = df['special_char_count'] * df['number_count']

# Interaction features for test
test_df['weight_times_ipq'] = test_df['weight_oz'] * test_df['ipq']
test_df['price_per_weight'] = test_df['weight_oz'] / (test_df['ipq'] + 1)
test_df['complexity_score'] = test_df['special_char_count'] * test_df['number_count']


feature_cols = [
    'sample_id', 'price',
    # IPQ features
    'ipq', 'ipq_squared', 'ipq_log',
    # Text features
    'text_length', 'word_count', 'avg_word_length', 'text_length_log',
    'bullet_count', 'number_count', 'uppercase_ratio', 'special_char_count',
    # Weight/Volume
    'weight_oz', 'volume_floz', 'weight_per_unit', 'volume_per_unit',
    # Size
    'max_dimension',
    # Brand
    'brand_encoded', 'brand_frequency',
    # Category & Material
    'category_encoded', 'material_encoded',
    # Indicators
    'has_discount', 'is_premium', 'is_organic'
]

test_feature_cols = [col for col in feature_cols if col != 'price']

train_features = train_df[feature_cols]
test_features = test_df[test_feature_cols]

train_features.to_csv('train_features_v2.csv', index=False)
test_features.to_csv('test_features_v2.csv', index=False)

print(f"\nSaved train_features_v2.csv: {train_features.shape}")
print(f"Saved test_features_v2.csv: {test_features.shape}")

# ============================================================================
# 11. SUMMARY
# ============================================================================
print("\n" + "="*80)
print("FEATURE ENGINEERING V2 SUMMARY")
print("="*80)

print(f"\nTotal features: {len(feature_cols) - 2}")  # Exclude sample_id and price

print("\nFeature improvements:")
print(f"  ✅ Brand extraction: {train_df['brand'].nunique()} unique brands (vs 16,911 before)")
print(f"  ✅ IPQ extraction: improved validation")
print(f"  ✅ NEW: Material extraction ({(train_df['material'] != 'unknown').sum()} products)")
print(f"  ✅ NEW: Dimension extraction ({(train_df['max_dimension'] > 0).sum()} products)")
print(f"  ✅ NEW: Brand frequency feature")
print(f"  ✅ NEW: Premium/organic indicators")
print(f"  ✅ Improved category classification")

print("\n" + "="*80)
print("Feature engineering v2 complete!")
print("="*80)
print("\nNext: Merge with embeddings and retrain model")