"""sentiment_lite — تحليل مشاعر النص العربي بـ Naive Bayes من الصفر."""

from .model import NaiveBayes, cross_validate
from .features import char_ngrams, word_features

__all__ = ["NaiveBayes", "cross_validate", "char_ngrams", "word_features"]
__version__ = "1.0.0"
