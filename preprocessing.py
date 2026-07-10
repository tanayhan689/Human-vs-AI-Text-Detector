"""
preprocessing.py
----------------
Feature engineering pipeline for Human vs AI text classification.
Extracts linguistic, stylistic, and statistical features from raw text.
"""

import re
import string
import numpy as np
import pandas as pd
from typing import Union


# ---------------------------------------------------------------------------
# Linguistic feature extraction
# ---------------------------------------------------------------------------

def count_typos(text: str) -> int:
    """
    Rough typo proxy: tokens that are all-lowercase but contain no vowels
    (e.g. 'krna', 'bhool') or end with truncated suffixes.
    """
    tokens = text.lower().split()
    vowels = set("aeiou")
    count = 0
    for t in tokens:
        t_clean = t.strip(string.punctuation)
        if len(t_clean) > 2 and not any(c in vowels for c in t_clean):
            count += 1
    return count


def has_emoji(text: str) -> int:
    """Returns 1 if the text contains any emoji character."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F9FF"
        "\U00002702-\U000027B0"
        "]+",
        flags=re.UNICODE,
    )
    return int(bool(emoji_pattern.search(text)))


def avg_word_length(text: str) -> float:
    """Average character length of words in the text."""
    words = [w.strip(string.punctuation) for w in text.split() if w.strip(string.punctuation)]
    if not words:
        return 0.0
    return np.mean([len(w) for w in words])


def lexical_diversity(text: str) -> float:
    """Type-token ratio: unique_words / total_words."""
    tokens = text.lower().split()
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def uppercase_ratio(text: str) -> float:
    """Ratio of uppercase letters to total letters."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def punctuation_density(text: str) -> float:
    """Ratio of punctuation characters to total characters."""
    if not text:
        return 0.0
    return sum(1 for c in text if c in string.punctuation) / len(text)


def starts_with_lowercase(text: str) -> int:
    """Returns 1 if the text starts with a lowercase letter (informal signal)."""
    stripped = text.strip()
    if stripped and stripped[0].isalpha():
        return int(stripped[0].islower())
    return 0


def informal_word_count(text: str) -> int:
    """
    Count of informal/slang tokens that are strong Human indicators
    (lol, omg, honestly, idk, gonna, kinda, etc.).
    """
    informal = {
        "lol", "lmao", "omg", "idk", "gonna", "wanna", "kinda",
        "honestly", "tbh", "ngl", "btw", "smh", "imo", "irl", "brb",
    }
    tokens = set(re.findall(r"\b\w+\b", text.lower()))
    return len(tokens & informal)


def ai_phrase_count(text: str) -> int:
    """
    Count of phrases highly associated with AI-generated text.
    """
    ai_patterns = [
        r"deep learning",
        r"machine learning",
        r"artificial intelligence",
        r"generative ai",
        r"data.driven",
        r"enabling\s+\w+",
        r"transforming\s+\w+",
        r"widely used",
        r"significantly",
        r"efficiently",
        r"optimizing",
    ]
    count = 0
    text_lower = text.lower()
    for pat in ai_patterns:
        count += len(re.findall(pat, text_lower))
    return count


def char_count(text: str) -> int:
    return len(text)


def word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# Main feature builder
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "complexity_score",
    "grammar_errors_count",
    "sentence_length",
    "char_count",
    "word_count",
    "avg_word_length",
    "lexical_diversity",
    "uppercase_ratio",
    "punctuation_density",
    "starts_with_lowercase",
    "has_emoji",
    "informal_word_count",
    "ai_phrase_count",
    "typo_count",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a DataFrame with at minimum 'text', 'complexity_score',
    'grammar_errors_count', 'sentence_length' columns, return a
    feature DataFrame suitable for model training/inference.
    """
    feats = df[["complexity_score", "grammar_errors_count", "sentence_length"]].copy()

    feats["char_count"]            = df["text"].apply(char_count)
    feats["word_count"]            = df["text"].apply(word_count)
    feats["avg_word_length"]       = df["text"].apply(avg_word_length)
    feats["lexical_diversity"]     = df["text"].apply(lexical_diversity)
    feats["uppercase_ratio"]       = df["text"].apply(uppercase_ratio)
    feats["punctuation_density"]   = df["text"].apply(punctuation_density)
    feats["starts_with_lowercase"] = df["text"].apply(starts_with_lowercase)
    feats["has_emoji"]             = df["text"].apply(has_emoji)
    feats["informal_word_count"]   = df["text"].apply(informal_word_count)
    feats["ai_phrase_count"]       = df["text"].apply(ai_phrase_count)
    feats["typo_count"]            = df["text"].apply(count_typos)

    return feats[FEATURE_NAMES]


def build_features_single(
    text: str,
    complexity_score: float = 0.5,
    grammar_errors_count: int = 0,
    sentence_length: int = 10,
) -> pd.DataFrame:
    """
    Convenience wrapper for single-text inference (used by the Streamlit app).
    Returns a single-row feature DataFrame.
    """
    row = {
        "text": text,
        "complexity_score": complexity_score,
        "grammar_errors_count": grammar_errors_count,
        "sentence_length": sentence_length,
    }
    return build_features(pd.DataFrame([row]))
