import re
import string

class TextPreprocessor:
    """
    Handles the cleaning and normalization of text data.
    """
    def __init__(self):
        # We define a set of punctuation to remove
        self.punctuation = string.punctuation

    def clean(self, text):
        if not isinstance(text, str):
            return ""

        # 1. Convert to lowercase
        text = text.lower()

        # 2. Remove URLs (common in spam)
        text = re.sub(r'https?://\S+|www\.\S+', '', text)

        # 3. Remove punctuation
        text = text.translate(str.maketrans('', '', self.punctuation))

        # 4. Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # 5. Remove extra whitespace
        text = " ".join(text.split())

        return text

    def preprocess_dataframe(self, df, text_column='text'):
        """Applies cleaning to an entire dataframe column."""
        df['cleaned_text'] = df[text_column].apply(self.clean)
        return df