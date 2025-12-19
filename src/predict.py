import joblib
import os
import numpy as np
from src.preprocess import TextPreprocessor

class SpamClassifier:
    def __init__(self):
        # Path to models
        self.model_dir = 'models'
        
        # Load the Preprocessor
        self.preprocessor = TextPreprocessor()
        
        # Load the saved components
        try:
            self.vectorizer = joblib.load(os.path.join(self.model_dir, 'tfidf_vectorizer.pkl'))
            self.neuro_model = joblib.load(os.path.join(self.model_dir, 'logistic_model.pkl'))
            self.fuzzy_sys = joblib.load(os.path.join(self.model_dir, 'anfis_model.pkl'))
        except FileNotFoundError as e:
            print(f"Error: Model files missing. {e}")
            raise

    def classify(self, raw_text):
        """
        Runs text through the Neuro-Fuzzy pipeline.
        """
        # 1. Preprocess
        clean_text = self.preprocessor.clean(raw_text)
        
        # 2. Feature Extraction (TF-IDF)
        features = self.vectorizer.transform([clean_text])
        
        # 3. Neuro Step: Get Spam Probability
        # predict_proba returns [prob_ham, prob_spam]
        prob_spam = self.neuro_model.predict_proba(features)[0][1]
        
        # 4. Fuzzy Step: Refine Decision
        # Pass the probability into the fuzzy controller
        self.fuzzy_sys.input['probability'] = prob_spam
        self.fuzzy_sys.compute()
        
        fuzzy_score = self.fuzzy_sys.output['decision']
        
        # 5. Final Categorization
        if fuzzy_score < 0.4:
            label = "HAM"
            confidence = (1 - fuzzy_score) * 100
        elif 0.4 <= fuzzy_score <= 0.6:
            label = "UNCERTAIN (SUSPICIOUS)"
            confidence = 50.0 # High uncertainty
        else:
            label = "SPAM"
            confidence = fuzzy_score * 100
            
        return {
            "text": raw_text,
            "neuro_probability": round(float(prob_spam), 4),
            "fuzzy_score": round(float(fuzzy_score), 4),
            "label": label,
            "confidence": f"{round(confidence, 2)}%"
        }

if __name__ == "__main__":
    # Quick test for Offline Mode
    classifier = SpamClassifier()
    test_msg = "CONGRATULATIONS! You've won a $1000 gift card. Call 0800-SPAM to claim now!"
    result = classifier.classify(test_msg)
    
    print("\n--- Classification Result ---")
    for key, value in result.items():
        print(f"{key.capitalize()}: {value}")