import time
from collections import OrderedDict
from typing import Any, Optional

class TTLCache:
    """Simple in-memory TTL cache for price data"""
    def __init__(self, maxsize: int = 100, ttl: int = 5):
        self.maxsize = maxsize
        self.ttl = ttl
        self._cache = OrderedDict()

    def get(self, key: str) -> Optional[Any]:
        if key not in self._cache:
            return None
        value, timestamp = self._cache[key]
        if time.time() - timestamp > self.ttl:
            del self._cache[key]
            return None
        # Move to end (LRU)
        self._cache.move_to_end(key)
        return value

    def set(self, key: str, value: Any):
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = (value, time.time())
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)

    def clear(self):
        self._cache.clear()


# Global price cache (5 second TTL)
price_cache = TTLCache(maxsize=50, ttl=5)