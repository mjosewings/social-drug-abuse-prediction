"""Reddit data collector using PRAW."""
import sys
from pathlib import Path

# Add project root for config import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
from datetime import datetime
from typing import List, Optional

from .base import SocialMediaPost

try:
    import praw
except ImportError:
    praw = None


class RedditCollector:
    """Collect posts and comments from Reddit subreddits."""

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        user_agent: Optional[str] = None,
    ):
        if praw is None:
            raise ImportError("Install praw: pip install praw")
        from config.settings import (
            REDDIT_CLIENT_ID,
            REDDIT_CLIENT_SECRET,
            REDDIT_USER_AGENT,
        )

        self.client_id = client_id or REDDIT_CLIENT_ID
        self.client_secret = client_secret or REDDIT_CLIENT_SECRET
        self.user_agent = user_agent or REDDIT_USER_AGENT
        self._reddit = None

    @property
    def reddit(self):
        if self._reddit is None:
            if not self.client_id or not self.client_secret:
                raise ValueError("Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET (e.g. in .env)")
            self._reddit = praw.Reddit(
                client_id=self.client_id,
                client_secret=self.client_secret,
                user_agent=self.user_agent,
            )
        return self._reddit

    def collect_subreddit(
        self,
        subreddit_name: str,
        limit: int = 500,
        sort: str = "hot",
        time_filter: str = "month",
    ) -> List[SocialMediaPost]:
        """Fetch posts from a subreddit."""
        posts = []
        sub = self.reddit.subreddit(subreddit_name)
        method = getattr(sub, sort, sub.hot)

        if sort == "hot":
            gen = method(limit=limit)
        elif sort == "top":
            gen = method(time_filter=time_filter, limit=limit)
        else:
            gen = method(limit=limit)

        for submission in gen:
            if not submission.selftext and not submission.title:
                continue
            text = f"{submission.title}\n{submission.selftext}".strip()
            posts.append(
                SocialMediaPost(
                    platform="reddit",
                    post_id=submission.id,
                    text=text,
                    author_id=str(submission.author) if submission.author else None,
                    created_at=datetime.fromtimestamp(submission.created_utc),
                    url=f"https://reddit.com{submission.permalink}",
                    metadata={
                        "subreddit": subreddit_name,
                        "score": submission.score,
                        "num_comments": submission.num_comments,
                    },
                )
            )
        return posts

    def collect_multiple_subreddits(
        self,
        subreddit_names: List[str],
        limit_per_sub: int = 200,
        **kwargs,
    ) -> pd.DataFrame:
        """Collect from multiple subreddits and return a DataFrame."""
        all_posts = []
        for name in subreddit_names:
            try:
                posts = self.collect_subreddit(name, limit=limit_per_sub, **kwargs)
                all_posts.extend(posts)
            except Exception as e:
                print(f"Warning: failed to collect r/{name}: {e}")
        return pd.DataFrame([p.to_dict() for p in all_posts])
