import pandas as pd
import numpy as np
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("Enhanced Feature Engineering v3 - With NLP Features")
print("="*80)

# Load data
train_df = pd.read_csv('student_resource/dataset/train.csv')
test_df = pd.read_csv('student_resource/dataset/test.csv')

print(f"\nTrain samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")

# ============================================================================
# PART 1: ALL v2 FEATURES (from your working baseline)
# ============================================================================

# [Include all your v2 feature engineering code here - brand, IPQ, material, etc.]
# I'll skip repeating it for brevity, but you should include ALL of it

# For now, assuming those features are already created...
# Let me focus on the NEW NLP features

# ============================================================================
# PART 2: ADVANCED NLP FEATURES (NEW)
# ============================================================================

print("\n" + "="*80)
print("ADVANCED NLP FEATURES")
print("="*80)

def extract_nlp_features(text):
    """
    Extract advanced NLP features from text.
    Returns a dictionary of features.
    """
    if pd.isna(text) or not isinstance(text, str):
        text = ""
    
    text_lower = text.lower()
    words = text.split()
    
    features = {}
    
    # 1. Sentiment/Quality indicators
    positive_words = ['premium', 'deluxe', 'best', 'quality', 'professional', 
                     'luxury', 'superior', 'excellent', 'perfect', 'ultimate',
                     'advanced', 'enhanced', 'improved', 'top', 'elite']
    
    negative_words = ['cheap', 'budget', 'basic', 'standard', 'simple',
                     'discount', 'clearance', 'refurbished', 'used']
    
    features['positive_word_count'] = sum(1 for word in positive_words if word in text_lower)
    features['negative_word_count'] = sum(1 for word in negative_words if word in text_lower)
    features['sentiment_ratio'] = features['positive_word_count'] - features['negative_word_count']
    
    # 2. Product attribute richness
    attribute_keywords = ['features', 'includes', 'specifications', 'dimensions',
                         'material', 'color', 'size', 'weight', 'capacity']
    features['attribute_richness'] = sum(1 for kw in attribute_keywords if kw in text_lower)
    
    # 3. Numerical density (prices, measurements, etc.)
    numbers = re.findall(r'\d+\.?\d*', text)
    features['number_density'] = len(numbers) / (len(words) + 1)
    features['has_decimal_numbers'] = int(any('.' in num for num in numbers))
    
    # 4. Question marks (product questions/features)
    features['question_count'] = text.count('?')
    
    # 5. Exclamation marks (emphasis)
    features['exclamation_count'] = text.count('!')
    
    # 6. Parentheses usage (additional info)
    features['parenthesis_count'] = text.count('(') + text.count(')')
    
    # 7. Comma density (list richness)
    features['comma_density'] = text.count(',') / (len(words) + 1)
    
    # 8. Colon usage (specifications)
    features['colon_count'] = text.count(':')
    
    # 9. Hyphen usage (compound descriptors)
    features['hyphen_count'] = text.count('-')
    
    # 10. Slash usage (alternatives, measurements)
    features['slash_count'] = text.count('/')
    
    # 11. Unique word ratio (vocabulary richness)
    if len(words) > 0:
        features['unique_word_ratio'] = len(set(words)) / len(words)
    else:
        features['unique_word_ratio'] = 0
    
    # 12. Average sentence length
    sentences = text.split('.')
    sentences = [s for s in sentences if len(s.strip()) > 0]
    if len(sentences) > 0:
        features['avg_sentence_length'] = len(words) / len(sentences)
    else:
        features['avg_sentence_length'] = len(words)
    
    # 13. Capital letter sequences (brand names, acronyms)
    capital_sequences = re.findall(r'[A-Z]{2,}', text)
    features['capital_sequence_count'] = len(capital_sequences)
    
    # 14. Measurement unit presence
    measurement_units = ['oz', 'lb', 'kg', 'g', 'ml', 'l', 'gal', 
                        'inch', 'ft', 'cm', 'mm', 'm']
    features['measurement_unit_count'] = sum(1 for unit in measurement_units if unit in text_lower)
    
    # 15. Color mentions
    colors = ['black', 'white', 'red', 'blue', 'green', 'yellow', 
             'orange', 'purple', 'pink', 'brown', 'gray', 'silver', 'gold']
    features['color_mentions'] = sum(1 for color in colors if color in text_lower)
    
    # 16. Size descriptor presence
    sizes = ['small', 'medium', 'large', 'xl', 'xxl', 'mini', 'micro', 'giant', 'jumbo']
    features['size_descriptor_count'] = sum(1 for size in sizes if size in text_lower)
    
    # 17. Quantity descriptors
    quantity_words = ['pack', 'set', 'bundle', 'case', 'box', 'pair', 'dozen']
    features['quantity_descriptor_count'] = sum(1 for qw in quantity_words if qw in text_lower)
    
    # 18. Power/voltage indicators (electronics)
    features['has_voltage'] = int(bool(re.search(r'\d+\s*v\b|\d+\s*volt', text_lower)))
    features['has_wattage'] = int(bool(re.search(r'\d+\s*w\b|\d+\s*watt', text_lower)))
    
    # 19. Percentage mentions (discounts, ingredients)
    features['percentage_count'] = text.count('%')
    
    # 20. Word length statistics
    if len(words) > 0:
        word_lengths = [len(w) for w in words]
        features['max_word_length'] = max(word_lengths)
        features['min_word_length'] = min(word_lengths)
        features['word_length_std'] = np.std(word_lengths)
    else:
        features['max_word_length'] = 0
        features['min_word_length'] = 0
        features['word_length_std'] = 0
    
    return features

print("Extracting NLP features for train data...")
train_nlp_features = train_df['catalog_content'].apply(extract_nlp_features)
train_nlp_df = pd.DataFrame(train_nlp_features.tolist())

print("Extracting NLP features for test data...")
test_nlp_features = test_df['catalog_content'].apply(extract_nlp_features)
test_nlp_df = pd.DataFrame(test_nlp_features.tolist())

print(f"\nNLP features extracted: {train_nlp_df.shape[1]} features")
print(f"Sample NLP features: {list(train_nlp_df.columns)[:5]}")

# Add NLP features to dataframes
for col in train_nlp_df.columns:
    train_df[col] = train_nlp_df[col]
    test_df[col] = test_nlp_df[col]

# ============================================================================
# PART 3: ALL ORIGINAL v2 FEATURES
# ============================================================================
# Now include ALL your v2 features from the working baseline

# Brand extraction (from your v2)
KNOWN_BRANDS = {
    'apple', 'samsung', 'sony', 'lg', 'panasonic', 'canon', 'nikon', 'dell', 
    'hp', 'lenovo', 'asus', 'acer', 'microsoft', 'logitech', 'philips',
    'nestle', 'kraft', 'heinz', 'kellogs', 'general mills', 'pepsi', 'coca cola',
    'starbucks', 'folgers', 'maxwell house', 'lipton', 'twinings', 'tetley',
    'hershey', 'mars', 'cadbury', 'lindt', 'ferrero', 'toblerone',
    'loreal', 'olay', 'neutrogena', 'dove', 'nivea', 'garnier', 'pantene',
    'head shoulders', 'gillette', 'oral b', 'colgate', 'listerine',
    'tide', 'downy', 'bounce', 'gain', 'lysol', 'clorox', 'windex', 'pledge',
    'bounty', 'charmin', 'kleenex', 'scott', 'cottonelle',
    'pampers', 'huggies', 'gerber', 'similac', 'enfamil', 'johnson',
    'purina', 'pedigree', 'iams', 'blue buffalo', 'royal canin',
    'nike', 'adidas', 'under armour', 'puma', 'reebok', 'coleman', 'igloo',
    'amazon', 'kirkland', 'great value', 'equate', 'member mark'
}

GENERIC_TERMS = {
    'premium', 'organic', 'natural', 'fresh', 'pure', 'classic', 'original',
    'choice', 'select', 'value', 'best', 'top', 'super', 'ultra', 'mega',
    'basic', 'standard', 'deluxe', 'professional', 'commercial', 'item'
}

def extract_brand_improved(text):
    if pd.isna(text):
        return 'unknown'
    
    text_lower = text.lower()
    text_clean = re.sub(r'^item name:\s*', '', text_lower, flags=re.IGNORECASE)
    
    for brand in sorted(KNOWN_BRANDS, key=len, reverse=True):
        if brand in text_clean:
            return brand.title()
    
    words = text.split()
    candidates = []
    for i, word in enumerate(words[:5]):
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

print("\nExtracting brand features...")
train_df['brand'] = train_df['catalog_content'].apply(extract_brand_improved)
test_df['brand'] = test_df['catalog_content'].apply(extract_brand_improved)

brand_counts = train_df['brand'].value_counts()
rare_brands = brand_counts[brand_counts < 5].index
train_df['brand'] = train_df['brand'].apply(lambda x: 'other' if x in rare_brands else x)
test_df['brand'] = test_df['brand'].apply(lambda x: 'other' if x in rare_brands else x)

brand_freq = train_df['brand'].value_counts().to_dict()
train_df['brand_frequency'] = train_df['brand'].map(brand_freq)
test_df['brand_frequency'] = test_df['brand'].map(brand_freq).fillna(1)

# IPQ extraction
def extract_ipq_improved(text):
    if pd.isna(text):
        return 1
    
    text_lower = text.lower()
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
            if 1 <= quantity <= 500:
                return quantity
    return 1

print("Extracting IPQ...")
train_df['ipq'] = train_df['catalog_content'].apply(extract_ipq_improved)
test_df['ipq'] = test_df['catalog_content'].apply(extract_ipq_improved)

# Material extraction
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
    if pd.isna(text):
        return 'unknown'
    text_lower = text.lower()
    for material, keywords in MATERIALS.items():
        for keyword in keywords:
            if keyword in text_lower:
                return material
    return 'unknown'

print("Extracting material...")
train_df['material'] = train_df['catalog_content'].apply(extract_material)
test_df['material'] = test_df['catalog_content'].apply(extract_material)

# Dimensions
def extract_dimensions(text):
    if pd.isna(text):
        return 0
    patterns = [
        r'(\d+\.?\d*)\s*(?:inch|inches|in)',
        r'(\d+\.?\d*)\s*(?:cm|centimeter)',
        r'(\d+\.?\d*)\s*(?:ft|feet|foot)'
    ]
    dimensions = []
    for pattern in patterns:
        matches = re.findall(pattern, text.lower())
        dimensions.extend([float(m) for m in matches])
    return max(dimensions) if dimensions else 0

print("Extracting dimensions...")
train_df['max_dimension'] = train_df['catalog_content'].apply(extract_dimensions)
test_df['max_dimension'] = test_df['catalog_content'].apply(extract_dimensions)

# Text features
print("Creating text features...")
for df in [train_df, test_df]:
    df['text_length'] = df['catalog_content'].fillna('').str.len()
    df['word_count'] = df['catalog_content'].fillna('').str.split().str.len()
    df['avg_word_length'] = df['text_length'] / (df['word_count'] + 1)
    df['bullet_count'] = df['catalog_content'].fillna('').str.count('•|◦|◘|■')
    df['number_count'] = df['catalog_content'].fillna('').str.count(r'\d')
    df['uppercase_ratio'] = df['catalog_content'].fillna('').apply(
        lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1)
    )
    df['special_char_count'] = df['catalog_content'].fillna('').apply(
        lambda x: sum(1 for c in x if not c.isalnum() and not c.isspace())
    )
    df['text_length_log'] = np.log1p(df['text_length'])
    df['ipq_log'] = np.log1p(df['ipq'])
    df['ipq_squared'] = df['ipq'] ** 2

# Weight/Volume
def extract_weight_oz(text):
    if pd.isna(text):
        return 0
    text_lower = text.lower()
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
            if weight < 10000:
                return weight
    return 0

def extract_volume_floz(text):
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

print("Extracting weight/volume...")
train_df['weight_oz'] = train_df['catalog_content'].apply(extract_weight_oz)
test_df['weight_oz'] = test_df['catalog_content'].apply(extract_weight_oz)
train_df['volume_floz'] = train_df['catalog_content'].apply(extract_volume_floz)
test_df['volume_floz'] = test_df['catalog_content'].apply(extract_volume_floz)

train_df['weight_per_unit'] = train_df['weight_oz'] / (train_df['ipq'] + 1)
test_df['weight_per_unit'] = test_df['weight_oz'] / (test_df['ipq'] + 1)
train_df['volume_per_unit'] = train_df['volume_floz'] / (train_df['ipq'] + 1)
test_df['volume_per_unit'] = test_df['volume_floz'] / (test_df['ipq'] + 1)

# Category
def classify_category_improved(text):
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

print("Classifying categories...")
train_df['category'] = train_df['catalog_content'].apply(classify_category_improved)
test_df['category'] = test_df['catalog_content'].apply(classify_category_improved)

# Additional indicators
print("Creating indicator features...")
train_df['has_discount'] = train_df['catalog_content'].fillna('').str.contains(
    'discount|sale|off|save|deal|promo', case=False, regex=True
).astype(int)
test_df['has_discount'] = test_df['catalog_content'].fillna('').str.contains(
    'discount|sale|off|save|deal|promo', case=False, regex=True
).astype(int)

train_df['is_premium'] = train_df['catalog_content'].fillna('').str.contains(
    'premium|deluxe|professional|gourmet|luxury', case=False, regex=True
).astype(int)
test_df['is_premium'] = test_df['catalog_content'].fillna('').str.contains(
    'premium|deluxe|professional|gourmet|luxury', case=False, regex=True
).astype(int)

train_df['is_organic'] = train_df['catalog_content'].fillna('').str.contains(
    'organic|natural|eco|green|sustainable', case=False, regex=True
).astype(int)
test_df['is_organic'] = test_df['catalog_content'].fillna('').str.contains(
    'organic|natural|eco|green|sustainable', case=False, regex=True
).astype(int)

# Encoding
print("Encoding categorical features...")
from sklearn.preprocessing import LabelEncoder

le_brand = LabelEncoder()
train_df['brand_encoded'] = le_brand.fit_transform(train_df['brand'])
brand_mapping = dict(zip(le_brand.classes_, le_brand.transform(le_brand.classes_)))
test_df['brand_encoded'] = test_df['brand'].map(brand_mapping).fillna(-1).astype(int)

le_category = LabelEncoder()
train_df['category_encoded'] = le_category.fit_transform(train_df['category'])
category_mapping = dict(zip(le_category.classes_, le_category.transform(le_category.classes_)))
test_df['category_encoded'] = test_df['category'].map(category_mapping).fillna(-1).astype(int)

le_material = LabelEncoder()
train_df['material_encoded'] = le_material.fit_transform(train_df['material'])
material_mapping = dict(zip(le_material.classes_, le_material.transform(le_material.classes_)))
test_df['material_encoded'] = test_df['material'].map(material_mapping).fillna(-1).astype(int)

# Interaction features (FIXED - was the bug in your v2!)
print("Creating interaction features...")
train_df['weight_times_ipq'] = train_df['weight_oz'] * train_df['ipq']
train_df['price_per_weight'] = train_df['weight_oz'] / (train_df['ipq'] + 1)
train_df['complexity_score'] = train_df['special_char_count'] * train_df['number_count']

test_df['weight_times_ipq'] = test_df['weight_oz'] * test_df['ipq']
test_df['price_per_weight'] = test_df['weight_oz'] / (test_df['ipq'] + 1)
test_df['complexity_score'] = test_df['special_char_count'] * test_df['number_count']

# ============================================================================
# SAVE FEATURES
# ============================================================================
print("\n" + "="*80)
print("SAVING ENHANCED FEATURES")
print("="*80)

# Original v2 features
base_features = [
    'ipq', 'ipq_squared', 'ipq_log',
    'text_length', 'word_count', 'avg_word_length', 'text_length_log',
    'bullet_count', 'number_count', 'uppercase_ratio', 'special_char_count',
    'weight_oz', 'volume_floz', 'weight_per_unit', 'volume_per_unit',
    'max_dimension',
    'brand_encoded', 'brand_frequency',
    'category_encoded', 'material_encoded',
    'has_discount', 'is_premium', 'is_organic',
    'weight_times_ipq', 'price_per_weight', 'complexity_score'
]

# New NLP features
nlp_feature_names = list(train_nlp_df.columns)

# Combine all features
all_feature_cols = ['sample_id', 'price'] + base_features + nlp_feature_names

# For test, exclude price
test_feature_cols = [col for col in all_feature_cols if col != 'price']

# Save
train_features = train_df[all_feature_cols]
test_features = test_df[test_feature_cols]

train_features.to_csv('train_features_v3.csv', index=False)
test_features.to_csv('test_features_v3.csv', index=False)

print(f"\n✅ Saved train_features_v3.csv: {train_features.shape}")
print(f"✅ Saved test_features_v3.csv: {test_features.shape}")

# Summary
print("\n" + "="*80)
print("FEATURE SUMMARY")
print("="*80)
print(f"Total features: {len(all_feature_cols) - 2}")
print(f"  - Base v2 features: {len(base_features)}")
print(f"  - NEW NLP features: {len(nlp_feature_names)}")
print("\n✅ Enhanced feature engineering complete!")
print("="*80)