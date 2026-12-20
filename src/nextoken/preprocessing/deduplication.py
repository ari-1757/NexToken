"""Memory-efficient exact document deduplication using SHA-256 digests."""

from __future__ import annotations

import hashlib


class ExactDeduplicator:
    """Tracks seen documents via SHA-256 hashes to remove exact duplicates."""

    def __init__(self, *, case_sensitive: bool = True) -> None:
        self.case_sensitive = case_sensitive
        self._seen: set[bytes] = set()
        self.duplicate_count = 0

    def _digest(self, text: str) -> bytes:
        key = text if self.case_sensitive else text.lower()
        return hashlib.sha256(key.encode("utf-8")).digest()

    def is_duplicate(self, text: str) -> bool:
        """Return True if text has been seen before; otherwise record and return False."""
        digest = self._digest(text)
        if digest in self._seen:
            self.duplicate_count += 1
            return True
        self._seen.add(digest)
        return False

    @property
    def unique_count(self) -> int:
        return len(self._seen)

    def deduplicate(self, documents: list[str]) -> list[str]:
        """Return documents with exact duplicates removed while preserving order."""
        return [doc for doc in documents if not self.is_duplicate(doc)]
