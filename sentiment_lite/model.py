"""Multinomial Naive Bayes with Laplace smoothing, written out in full."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

from .features import char_ngrams, word_features

LABELS = ("positive", "negative")


def featurize(text: str) -> list[str]:
    return word_features(text) + char_ngrams(text)


class NaiveBayes:
    """Log-space Naive Bayes: no numpy, no scikit-learn, no surprises."""

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self.label_counts: Counter[str] = Counter()
        self.feature_counts: dict[str, Counter[str]] = {label: Counter() for label in LABELS}
        self.vocabulary: set[str] = set()
        self.total_documents = 0

    def train(self, samples: list[tuple[str, str]]) -> "NaiveBayes":
        if not samples:
            raise ValueError("مفيش بيانات تدريب")
        for text, label in samples:
            if label not in LABELS:
                raise ValueError(f"تصنيف غير معروف: {label}")
            self.label_counts[label] += 1
            self.total_documents += 1
            for feature in set(featurize(text)):
                self.feature_counts[label][feature] += 1
                self.vocabulary.add(feature)
        return self

    def _log_prior(self, label: str) -> float:
        return math.log((self.label_counts[label] + 1) / (self.total_documents + len(LABELS)))

    def _log_likelihood(self, label: str, feature: str) -> float:
        count = self.feature_counts[label][feature]
        total = sum(self.feature_counts[label].values())
        return math.log((count + self.alpha) / (total + self.alpha * (len(self.vocabulary) + 1)))

    def scores(self, text: str) -> dict[str, float]:
        """Log-probability per label; longer inputs are averaged so length does not dominate."""
        features = set(featurize(text))
        if not features:
            return {label: self._log_prior(label) for label in LABELS}
        result = {}
        for label in LABELS:
            total = self._log_prior(label)
            for feature in features:
                total += self._log_likelihood(label, feature)
            result[label] = total / len(features)
        return result

    def predict(self, text: str) -> str:
        scores = self.scores(text)
        return max(scores, key=scores.get)

    def predict_with_confidence(self, text: str) -> tuple[str, float]:
        scores = self.scores(text)
        best = max(scores, key=scores.get)
        # softmax over two labels gives a readable 0.5-1.0 confidence
        spread = scores[best] - min(scores.values())
        confidence = 1 / (1 + math.exp(-spread))
        return best, round(confidence, 3)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "alpha": self.alpha,
            "label_counts": dict(self.label_counts),
            "feature_counts": {label: dict(counter) for label, counter in self.feature_counts.items()},
            "vocabulary": sorted(self.vocabulary),
            "total_documents": self.total_documents,
        }, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NaiveBayes":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(alpha=payload["alpha"])
        model.label_counts = Counter(payload["label_counts"])
        model.feature_counts = {label: Counter(counts) for label, counts in payload["feature_counts"].items()}
        model.vocabulary = set(payload["vocabulary"])
        model.total_documents = payload["total_documents"]
        return model


def cross_validate(
    samples: list[tuple[str, str]], folds: int = 5, alpha: float = 0.3, seed: int = 13
) -> dict:
    """K-fold accuracy, computed by hand so the number is reproducible.

    The data is shuffled with a fixed seed first: a file that lists all the
    positives before all the negatives would otherwise put whole folds of one
    label into the test set and report nonsense.
    """
    if folds < 2:
        raise ValueError("folds لازم تكون 2 على الأقل")
    if len(samples) < folds:
        raise ValueError("البيانات أقل من عدد الطيات")
    samples = list(samples)
    random.Random(seed).shuffle(samples)
    fold_size = len(samples) // folds
    correct = 0
    for fold in range(folds):
        start = fold * fold_size
        end = len(samples) if fold == folds - 1 else start + fold_size
        test = samples[start:end]
        train = samples[:start] + samples[end:]
        model = NaiveBayes(alpha=alpha).train(train)
        correct += sum(1 for text, label in test if model.predict(text) == label)
    return {"folds": folds, "accuracy": round(correct / len(samples), 4), "samples": len(samples)}
