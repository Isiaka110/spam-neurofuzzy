import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer

class FeatureExtractor:
    def __init__(self, max_features=2000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english' # Removes common words like 'is', 'the', etc.
        )

    def fit_transform(self, texts):
        """Learns the vocabulary and returns the document-term matrix."""
        features = self.vectorizer.fit_transform(texts)
        return features

    def transform(self, texts):
        """Uses the learned vocabulary to transform new text."""
        return self.vectorizer.transform(texts)

    def save_vectorizer(self, path='models/tfidf_vectorizer.pkl'):
        """Saves the vectorizer for use in the API/Online mode."""
        joblib.dump(self.vectorizer, path)
        print(f"Vectorizer saved to {path}")

    def extract_handcrafted_features(self, df, text_column='text'):
        """
        Extracts additional numerical insights:
        - Message length
        - Digit count (spam often contains phone numbers/codes)
        """
        features = pd.DataFrame()
        features['msg_len'] = df[text_column].apply(len)
        features['digit_count'] = df[text_column].apply(lambda x: sum(c.isdigit() for c in x))
        return features.values