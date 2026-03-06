"""Inference: load model and predict at-risk vs non-risk from text."""
from pathlib import Path
from typing import List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

from src.preprocessing.pipeline import TextPreprocessor
from src.sentiment.vader_analysis import VaderSentimentAnalyzer


class RiskPredictor:
    """Load saved classifier, vectorizer, preprocessor; predict risk from raw text."""

    def __init__(self, model_dir: Union[str, Path]):
        model_dir = Path(model_dir)
        self.classifier = joblib.load(model_dir / "classifier.joblib")
        self.vectorizer = joblib.load(model_dir / "vectorizer.joblib")
        self.preprocessor = joblib.load(model_dir / "preprocessor.joblib")
        try:
            self.scaler = joblib.load(model_dir / "scaler.joblib")
        except FileNotFoundError:
            self.scaler = None
        self.sentiment_analyzer = VaderSentimentAnalyzer()

    def _prepare_features(self, texts: List[str], include_sentiment: bool = True):
        transformed = self.preprocessor.transform(texts)
        X_tfidf = self.vectorizer.transform(transformed)
        if include_sentiment:
            scores = self.sentiment_analyzer.analyze_batch(texts)
            sent = np.array([
                [s["compound"], s["neg"], s["pos"], s["neu"]] for s in scores
            ], dtype=np.float64)
            X = hstack([X_tfidf, sent]).tocsr()
        else:
            X = X_tfidf
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return X

    def predict(self, texts: Union[str, List[str]], include_sentiment: bool = True) -> np.ndarray:
        """Return predicted class (0 = non_risk, 1 = at_risk) for each text."""
        if isinstance(texts, str):
            texts = [texts]
        X = self._prepare_features(texts, include_sentiment=include_sentiment)
        return self.classifier.predict(X)

    def predict_proba(self, texts: Union[str, List[str]], include_sentiment: bool = True) -> np.ndarray:
        """Return P(non_risk), P(at_risk) for each text."""
        if isinstance(texts, str):
            texts = [texts]
        X = self._prepare_features(texts, include_sentiment=include_sentiment)
        return self.classifier.predict_proba(X)

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "text",
        include_sentiment: bool = True,
    ) -> pd.DataFrame:
        """Add columns risk_label (0/1) and risk_prob to DataFrame."""
        out = df.copy()
        texts = out[text_column].astype(str).tolist()
        out["risk_label"] = self.predict(texts, include_sentiment=include_sentiment)
        probs = self.predict_proba(texts, include_sentiment=include_sentiment)
        out["risk_prob"] = probs[:, 1]  # P(at_risk)
        return out
