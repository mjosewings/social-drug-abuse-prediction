"""Twitter/X data collector (placeholder – requires API v2 access)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from typing import List, Optional
from .base import SocialMediaPost

try:
    import tweepy
except ImportError:
    tweepy = None


class TwitterCollector:
    """Collect tweets by keyword search. Requires Twitter API v2 Bearer Token."""

    def __init__(self, bearer_token: Optional[str] = None):
        if tweepy is None:
            raise ImportError("Install tweepy: pip install tweepy")
        from config.settings import TWITTER_BEARER_TOKEN

        self.bearer_token = bearer_token or TWITTER_BEARER_TOKEN
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not self.bearer_token:
                raise ValueError("Set TWITTER_BEARER_TOKEN (e.g. in .env)")
            self._client = tweepy.Client(bearer_token=self.bearer_token)
        return self._client

    def search_tweets(
        self,
        query: str,
        max_results: int = 100,
        tweet_fields: Optional[List[str]] = None,
        user_fields: Optional[List[str]] = None,
    ) -> List[SocialMediaPost]:
        """Search recent tweets by query. Rate limits apply."""
        from datetime import datetime

        tweet_fields = tweet_fields or ["created_at", "public_metrics"]
        user_fields = user_fields or ["username"]

        response = self.client.search_recent_tweets(
            query=query,
            max_results=min(max_results, 100),
            tweet_fields=tweet_fields,
            user_fields=user_fields,
            expansions=["author_id"],
        )

        posts = []
        if not response.data:
            return posts

        users = {u.id: u for u in (response.includes.get("users") or [])}
        for tweet in response.data:
            author = users.get(tweet.author_id)
            author_id = author.username if author else str(tweet.author_id)
            posts.append(
                SocialMediaPost(
                    platform="twitter",
                    post_id=tweet.id,
                    text=tweet.text,
                    author_id=author_id,
                    created_at=tweet.created_at,
                    url=f"https://twitter.com/i/status/{tweet.id}",
                    metadata=getattr(tweet, "public_metrics", None) or {},
                )
            )
        return posts
