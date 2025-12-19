import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from src.feature_extraction import FeatureExtractor

def train_neuro_model():
    # 1. Load the processed data
    data_path = 'data/processed_spam_dataset.csv'
    if not os.path.exists(data_path):
        print("Error: Processed data not found. Run preprocessing first.")
        return

    df = pd.read_csv(data_path)
    # Ensure no empty strings from preprocessing
    df['cleaned_text'] = df['cleaned_text'].fillna('empty')

    # 2. Extract Features
    # We re-initialize the extractor to fit on the training data
    extractor = FeatureExtractor()
    X = extractor.fit_transform(df['cleaned_text'])
    
    # Map labels: 'spam' -> 1, 'ham' -> 0
    y = df['label'].map({'spam': 1, 'ham': 0})

    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Train Logistic Regression (The "Neuro" unit)
    print("Training Logistic Regression model...")
    model = LogisticRegression(solver='liblinear')
    model.fit(X_train, y_train)

    # 5. Evaluate
    predictions = model.predict(X_test)
    print("\n--- Model Performance ---")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
    print(classification_report(y_test, predictions))

    # 6. Save Model and Vectorizer
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/logistic_model.pkl')
    extractor.save_vectorizer('models/tfidf_vectorizer.pkl')
    print("Neuro model and vectorizer saved to /models")

if __name__ == "__main__":
    train_neuro_model()