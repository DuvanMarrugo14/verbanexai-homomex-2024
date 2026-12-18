"""Command-line inference for HOMO-MEX Track 1."""

import argparse
import json

from .classify import TransformerClassifier, classify_csv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Saved model directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", action="append", help="Text to classify; repeatable")
    source.add_argument("--input-csv", help="CSV file to classify")
    parser.add_argument("--text-column", default="content")
    parser.add_argument("--output", default="artifacts/predictions.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    classifier = TransformerClassifier(args.model_dir)

    if args.text:
        print(json.dumps(classifier.predict(args.text), ensure_ascii=False, indent=2))
        return

    output_path = classify_csv(
        args.input_csv, args.output, classifier, text_column=args.text_column
    )
    print(f"Predictions written to {output_path}")


if __name__ == "__main__":
    main()
