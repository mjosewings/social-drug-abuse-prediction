"""Base types and interfaces for social media data collection."""
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class SocialMediaPost:
    """Unified representation of a post from any platform."""

    platform: str
    post_id: str
    text: str
    author_id: Optional[str] = None
    created_at: Optional[datetime] = None
    url: Optional[str] = None
    metadata: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "platform": self.platform,
            "post_id": self.post_id,
            "text": self.text,
            "author_id": self.author_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "url": self.url,
            "metadata": self.metadata or {},
        }
