"""Sentiment and emotion analysis."""
from .vader_analysis import VaderSentimentAnalyzer, analyze_sentiment_batch

__all__ = ["VaderSentimentAnalyzer", "analyze_sentiment_batch"]
