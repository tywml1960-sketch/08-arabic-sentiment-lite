"""Features that work on Egyptian Arabic: words plus character n-grams.

Character n-grams matter here because Arabic is morphologically rich: "بيعجبه",
"عجبني" and "معجبنيش" share roots that word-level features miss on small data.
"""

from __future__ import annotations

import re

DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
LETTER_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def normalize(text: str) -> str:
    text = DIACRITICS.sub("", text).translate(LETTER_MAP).replace("\u0640", "")
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def word_features(text: str) -> list[str]:
    return [f"w:{word}" for word in normalize(text).split()]


def char_ngrams(text: str, low: int = 3, high: int = 5) -> list[str]:
    """Character n-grams over word boundaries, padded so prefixes count."""
    features: list[str] = []
    for word in normalize(text).split():
        padded = f"_{word}_"
        for size in range(low, high + 1):
            for start in range(len(padded) - size + 1):
                features.append(f"c:{padded[start:start + size]}")
    return features
