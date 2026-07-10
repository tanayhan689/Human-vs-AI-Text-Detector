"""
predict.py
----------
Lightweight inference wrapper used by the Streamlit app and CLI.

Usage (CLI):
    python src/predict.py "This text was written by a human i think lol"
"""

import os
import sys
import json
import pickle
import argparse
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

MODEL_PATH = os.path.join(ROOT, "models", "best_model.pkl")
META_PATH  = os.path.join(ROOT, "models", "model_meta.json")

from preprocessing import build_features_single, FEATURE_NAMES  # noqa


class HumanAIClassifier:
    """Thin wrapper around the persisted sklearn Pipeline."""

    def __init__(self, model_path: str = MODEL_PATH, meta_path: str = META_PATH):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(meta_path, "r") as f:
            self.meta = json.load(f)

    def predict(
        self,
        text: str,
        complexity_score: float = 0.5,
        grammar_errors_count: int = 0,
        sentence_length: int = 10,
    ) -> dict:
        """
        Returns a dict with:
            label       : "Human" | "AI"
            confidence  : probability of predicted class (0–1)
            ai_prob     : P(AI)
            human_prob  : P(Human)
            features    : dict of engineered feature values
        """
        X = build_features_single(
            text=text,
            complexity_score=complexity_score,
            grammar_errors_count=grammar_errors_count,
            sentence_length=sentence_length,
        )
        proba = self.model.predict_proba(X)[0]
        ai_prob    = float(proba[1])
        human_prob = float(proba[0])
        label      = "AI" if ai_prob > 0.5 else "Human"
        confidence = max(ai_prob, human_prob)

        return {
            "label":      label,
            "confidence": confidence,
            "ai_prob":    ai_prob,
            "human_prob": human_prob,
            "features":   X.iloc[0].to_dict(),
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Predict Human vs AI for a text snippet.")
    parser.add_argument("text", type=str, help="Text to classify")
    parser.add_argument("--complexity", type=float, default=0.5)
    parser.add_argument("--grammar-errors", type=int, default=0)
    parser.add_argument("--sentence-length", type=int, default=10)
    args = parser.parse_args()

    clf    = HumanAIClassifier()
    result = clf.predict(
        text=args.text,
        complexity_score=args.complexity,
        grammar_errors_count=args.grammar_errors,
        sentence_length=args.sentence_length,
    )

    print(f"\n  Text       : {args.text[:80]}{'…' if len(args.text) > 80 else ''}")
    print(f"  Prediction : {result['label']}  (confidence: {result['confidence']:.1%})")
    print(f"  P(AI)      : {result['ai_prob']:.3f}")
    print(f"  P(Human)   : {result['human_prob']:.3f}")
    print("\n  Feature values:")
    for k, v in result["features"].items():
        print(f"    {k:<28} {v:.4f}")


if __name__ == "__main__":
    main()
