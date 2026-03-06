"""Preprocessing pipeline: cleaning, tokenization, stemming, BoW, TF-IDF."""
import re
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


def _ensure_nltk_data():
    """Download required NLTK data if missing."""
    if not NLTK_AVAILABLE:
        return
    for resource in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.data.find(f"tokenizers/{resource}" if resource == "punkt" else f"corpora/{resource}")
        except LookupError:
            if resource == "punkt":
                nltk.download("punkt", quiet=True)
            elif resource == "punkt_tab":
                nltk.download("punkt_tab", quiet=True)
            elif resource == "stopwords":
                nltk.download("stopwords", quiet=True)


class TextPreprocessor:
    """Clean and normalize text: lowercase, remove URLs/numbers, tokenize, stem, remove stop words."""

    def __init__(
        self,
        lower: bool = True,
        remove_urls: bool = True,
        remove_numbers: bool = True,
        remove_extra_whitespace: bool = True,
        use_stemming: bool = True,
        remove_stop_words: bool = True,
        custom_stop_words: Optional[List[str]] = None,
        min_token_len: int = 2,
    ):
        self.lower = lower
        self.remove_urls = remove_urls
        self.remove_numbers = remove_numbers
        self.remove_extra_whitespace = remove_extra_whitespace
        self.use_stemming = use_stemming
        self.remove_stop_words = remove_stop_words
        self.custom_stop_words = set(custom_stop_words or [])
        self.min_token_len = min_token_len
        self._stop = set()
        self._stemmer = PorterStemmer() if NLTK_AVAILABLE else None
        if NLTK_AVAILABLE:
            _ensure_nltk_data()
            self._stop = set(stopwords.words("english")) | self.custom_stop_words

    def clean(self, text: str) -> str:
        """Single-document cleaning."""
        if not isinstance(text, str) or not text.strip():
            return ""
        s = text
        if self.lower:
            s = s.lower()
        if self.remove_urls:
            s = re.sub(r"https?://\S+|www\.\S+", " ", s)
        if self.remove_numbers:
            s = re.sub(r"\d+", " ", s)
        if self.remove_extra_whitespace:
            s = re.sub(r"\s+", " ", s).strip()
        return s

    def tokenize(self, text: str) -> List[str]:
        """Tokenize and optionally stem and filter stop words."""
        cleaned = self.clean(text)
        if not cleaned:
            return []
        if NLTK_AVAILABLE:
            tokens = word_tokenize(cleaned)
        else:
            tokens = cleaned.split()
        out = []
        for t in tokens:
            if len(t) < self.min_token_len:
                continue
            if self.remove_stop_words and t in self._stop:
                continue
            if self.use_stemming and self._stemmer:
                t = self._stemmer.stem(t)
            out.append(t)
        return out

    def transform(self, texts: Union[List[str], pd.Series]) -> List[str]:
        """Transform a list/series of texts to space-joined tokenized form (for vectorizers)."""
        if isinstance(texts, pd.Series):
            texts = texts.tolist()
        return [" ".join(self.tokenize(t)) for t in texts]

    def fit_transform(self, texts: Union[List[str], pd.Series]) -> List[str]:
        """Alias for transform (no fitting needed)."""
        return self.transform(texts)


def get_tfidf_features(
    texts: Union[List[str], pd.Series],
    preprocessor: Optional[TextPreprocessor] = None,
    max_features: int = 5000,
    ngram_range: tuple = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
) -> np.ndarray:
    """Get TF-IDF matrix from raw texts."""
    preprocessor = preprocessor or TextPreprocessor()
    transformed = preprocessor.transform(texts)
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
    )
    return vectorizer.fit_transform(transformed), vectorizer


def get_bow_features(
    texts: Union[List[str], pd.Series],
    preprocessor: Optional[TextPreprocessor] = None,
    max_features: int = 5000,
    binary: bool = False,
) -> np.ndarray:
    """Get Bag-of-Words matrix from raw texts."""
    preprocessor = preprocessor or TextPreprocessor()
    transformed = preprocessor.transform(texts)
    vectorizer = CountVectorizer(max_features=max_features, binary=binary)
    return vectorizer.fit_transform(transformed), vectorizer
