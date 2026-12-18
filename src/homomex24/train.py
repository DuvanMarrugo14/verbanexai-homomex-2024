"""Train the BERT-based classifier used for HOMO-MEX 2024 Track 1."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from .model import SentimentClassifierWithCustomAttention

LABEL_TO_ID = {"P": 0, "NP": 1, "NR": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(filepath, text_column="content", label_column="label"):
    """Load and validate a Track 1 CSV file."""
    dataframe = pd.read_csv(filepath)
    missing = {text_column, label_column} - set(dataframe.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    dataframe = dataframe[[text_column, label_column]].dropna().copy()
    dataframe[text_column] = dataframe[text_column].astype(str).str.strip()
    dataframe[label_column] = dataframe[label_column].astype(str).str.strip()
    dataframe = dataframe[dataframe[text_column] != ""]

    unknown_labels = sorted(set(dataframe[label_column]) - set(LABEL_TO_ID))
    if unknown_labels:
        raise ValueError(f"Unknown Track 1 labels: {', '.join(unknown_labels)}")

    labels = dataframe[label_column].map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    texts = dataframe[text_column].to_numpy(dtype=object)
    counts = Counter(labels.tolist())
    if len(counts) != len(LABEL_TO_ID) or min(counts.values()) < 2:
        raise ValueError("The dataset must contain at least two rows for every label")
    return texts, labels


def oversample(texts, labels, seed):
    """Randomly oversample each class to the majority-class size."""
    rng = np.random.default_rng(seed)
    target_size = max(Counter(labels.tolist()).values())
    sampled_indices = []

    for label in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        sampled_indices.extend(
            rng.choice(indices, size=target_size, replace=len(indices) < target_size)
        )

    sampled_indices = np.asarray(sampled_indices)
    rng.shuffle(sampled_indices)
    return texts[sampled_indices], labels[sampled_indices]


def make_loader(tokenizer, texts, labels, max_length, batch_size, shuffle=False):
    encoded = tokenizer(
        texts.tolist(),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    dataset = TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        torch.tensor(labels, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_model(model, data_loader, device, epochs, learning_rate):
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    loss_function = CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for input_ids, attention_mask, labels in data_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            loss = loss_function(model(input_ids, attention_mask), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / max(len(data_loader), 1)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {average_loss:.4f}")


def evaluate_model(model, data_loader, device):
    model.eval()
    predictions = []
    labels = []
    with torch.inference_mode():
        for input_ids, attention_mask, batch_labels in data_loader:
            logits = model(input_ids.to(device), attention_mask.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(batch_labels.tolist())

    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=sorted(ID_TO_LABEL)
        ).tolist(),
    }


def cross_validate(texts, labels, tokenizer, args, device):
    class_counts = Counter(labels.tolist())
    if args.folds > min(class_counts.values()):
        raise ValueError(
            f"--folds cannot exceed the smallest class ({min(class_counts.values())})"
        )

    splitter = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    results = []
    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(texts, labels), start=1
    ):
        print(f"\nCross-validation fold {fold}/{args.folds}")
        train_texts, train_labels = oversample(
            texts[train_indices], labels[train_indices], args.seed + fold
        )
        train_loader = make_loader(
            tokenizer,
            train_texts,
            train_labels,
            args.max_length,
            args.batch_size,
            shuffle=True,
        )
        validation_loader = make_loader(
            tokenizer,
            texts[validation_indices],
            labels[validation_indices],
            args.max_length,
            args.batch_size,
        )
        model = SentimentClassifierWithCustomAttention(
            args.model_name, len(LABEL_TO_ID)
        )
        train_model(model, train_loader, device, args.epochs, args.learning_rate)
        metrics = evaluate_model(model, validation_loader, device)
        metrics["fold"] = fold
        results.append(metrics)
        print(
            f"Fold {fold} - accuracy: {metrics['accuracy']:.4f}, "
            f"macro-F1: {metrics['macro_f1']:.4f}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def save_model(model, tokenizer, output_dir, args, metrics):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "model.pt")
    tokenizer.save_pretrained(output_dir / "tokenizer")

    metadata = {
        "pretrained_model_name": args.model_name,
        "labels": {str(key): value for key, value in ID_TO_LABEL.items()},
        "max_length": args.max_length,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/track_1_dev.csv")
    parser.add_argument("--text-column", default="content")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--output-dir", default="artifacts/track1")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=90)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    texts, labels = load_dataset(args.data, args.text_column, args.label_column)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=args.test_size,
        stratify=labels,
        random_state=args.seed,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    cv_results = cross_validate(train_texts, train_labels, tokenizer, args, device)

    print("\nTraining final model")
    balanced_texts, balanced_labels = oversample(train_texts, train_labels, args.seed)
    train_loader = make_loader(
        tokenizer,
        balanced_texts,
        balanced_labels,
        args.max_length,
        args.batch_size,
        shuffle=True,
    )
    test_loader = make_loader(
        tokenizer,
        test_texts,
        test_labels,
        args.max_length,
        args.batch_size,
    )
    model = SentimentClassifierWithCustomAttention(args.model_name, len(LABEL_TO_ID))
    train_model(model, train_loader, device, args.epochs, args.learning_rate)
    test_metrics = evaluate_model(model, test_loader, device)

    metrics = {
        "cross_validation": cv_results,
        "mean_cv_macro_f1": float(
            np.mean([result["macro_f1"] for result in cv_results])
        ),
        "test": test_metrics,
    }
    save_model(model, tokenizer, args.output_dir, args, metrics)
    print(
        f"Test accuracy: {test_metrics['accuracy']:.4f}, "
        f"macro-F1: {test_metrics['macro_f1']:.4f}"
    )
    print(f"Model written to {args.output_dir}")


if __name__ == "__main__":
    main()
