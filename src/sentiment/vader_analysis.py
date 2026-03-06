"""VADER sentiment analysis for distress/emotion indicators."""
from typing import List, Optional, Dict, Any

import pandas as pd

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    SentimentIntensityAnalyzer = None


class VaderSentimentAnalyzer:
    """Wrapper around VADER for compound score and emotion-related metrics."""

    def __init__(self):
        if not VADER_AVAILABLE:
            raise ImportError("Install vaderSentiment: pip install vaderSentiment")
        self._analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> Dict[str, float]:
        """Return neg, neu, pos, compound for a single text."""
        if not text or not str(text).strip():
            return {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}
        return self._analyzer.polarity_scores(str(text))

    def analyze_batch(self, texts: List[str]) -> List[Dict[str, float]]:
        """Analyze a list of texts."""
        return [self.analyze(t) for t in texts]


def analyze_sentiment_batch(
    df: pd.DataFrame,
    text_column: str = "text",
    analyzer: Optional[VaderSentimentAnalyzer] = None,
) -> pd.DataFrame:
    """Add VADER sentiment columns to a DataFrame (compound, neg, pos, neu)."""
    if not VADER_AVAILABLE:
        raise ImportError("Install vaderSentiment: pip install vaderSentiment")
    analyzer = analyzer or VaderSentimentAnalyzer()
    scores = analyzer.analyze_batch(df[text_column].astype(str).tolist())
    out = df.copy()
    out["sentiment_compound"] = [s["compound"] for s in scores]
    out["sentiment_neg"] = [s["neg"] for s in scores]
    out["sentiment_pos"] = [s["pos"] for s in scores]
    out["sentiment_neu"] = [s["neu"] for s in scores]
    return out
