import pandas as pd
from src.preprocess import TextPreprocessor
from src.feature_extraction import FeatureExtractor
import os

# Load raw data
df = pd.read_csv('data/raw_spam_dataset.csv')

# Step 1: Preprocess
preprocessor = TextPreprocessor()
df = preprocessor.preprocess_dataframe(df)

# Step 2: Extract TF-IDF Features
extractor = FeatureExtractor()
tfidf_matrix = extractor.fit_transform(df['cleaned_text'])

# Step 3: Extract Handcrafted Features
manual_features = extractor.extract_handcrafted_features(df)

# Save processed data for the Neuro layer
df.to_csv('data/processed_spam_dataset.csv', index=False)
extractor.save_vectorizer()

print("Preprocessing complete. Data ready for Neuro-Fuzzy training.")