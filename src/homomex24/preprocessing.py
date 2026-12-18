import re

import emoji


def clean_text(text):
    """Remove URLs and mentions while retaining hashtag text and emoji meaning."""
    text = re.sub(r"https?://\S+|www\.\S+", "", str(text), flags=re.IGNORECASE)
    text = re.sub(r"@\w+", "", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    return " ".join(text.split())


class Preprocessing:
    def __init__(self, tokenizer):
        """Initialize preprocessing with a Transformers tokenizer."""
        self.tokenizer = tokenizer

    def clean_text(self, text):
        return clean_text(text)

    def preprocess(self, text, max_length):
        """Clean and tokenize one text for a Transformer model."""
        cleaned_text = self.clean_text(text)
        return self.tokenizer(
            cleaned_text,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
