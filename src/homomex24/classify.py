"""Inference helpers for trained HOMO-MEX Track 1 models."""

import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from .model import SentimentClassifierWithCustomAttention


class TransformerClassifier:
    """Load a saved model directory and classify one or more texts."""

    def __init__(self, model_dir, device=None):
        model_dir = Path(model_dir)
        metadata_path = model_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing model metadata: {metadata_path}")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.labels = {int(key): value for key, value in metadata["labels"].items()}
        self.max_length = int(metadata["max_length"])
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
        self.model = SentimentClassifierWithCustomAttention(
            pretrained_model_name=metadata["pretrained_model_name"],
            num_labels=len(self.labels),
        )
        try:
            state_dict = torch.load(
                model_dir / "model.pt", map_location=self.device, weights_only=True
            )
        except TypeError:  # PyTorch < 2.0 compatibility
            state_dict = torch.load(model_dir / "model.pt", map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, texts):
        """Return a label and confidence for every input text."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return []

        encoded = self.tokenizer(
            [str(text) for text in texts],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():
            logits = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=-1)
            confidence, predictions = probabilities.max(dim=1)

        return [
            {"label": self.labels[index], "confidence": float(score)}
            for index, score in zip(predictions.tolist(), confidence.tolist())
        ]


def classify_csv(input_path, output_path, classifier, text_column="content"):
    """Classify a CSV column and write labels and confidence scores."""
    dataframe = pd.read_csv(input_path)
    if text_column not in dataframe.columns:
        raise ValueError(f"Missing text column '{text_column}' in {input_path}")

    predictions = classifier.predict(dataframe[text_column].fillna("").tolist())
    result = dataframe.copy()
    result["prediction"] = [item["label"] for item in predictions]
    result["confidence"] = [item["confidence"] for item in predictions]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return output_path
