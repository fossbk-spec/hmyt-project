"""Bộ nhớ đệm LRU kết hợp TTL và khóa băm SHA-256 không lưu PII."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any, Mapping, Optional


def compute_cache_key(
    features: Mapping[str, Any],
    model_ver: str,
    ruleset_hash: str,
    rag_ver: str,
    explanation_mode: str = "auto",
    user_question: Optional[str] = None,
) -> str:
    """Tính khóa băm SHA-256 từ đặc trưng, phiên bản mô hình, ruleset và kho RAG."""
    normalized_features = {
        str(k): (None if v is None else v)
        for k, v in sorted(features.items(), key=lambda kv: str(kv[0]))
    }
    payload = {
        "features": normalized_features,
        "model_ver": model_ver,
        "ruleset_hash": ruleset_hash,
        "rag_ver": rag_ver,
        "explanation_mode": explanation_mode,
        "user_question": user_question or "",
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class LRUCacheWithTTL:
    """LRU Cache an toàn đa luồng với thời gian sống TTL (tính bằng giây)."""

    def __init__(self, max_size: int = 500, ttl_seconds: int = 1800) -> None:
        if max_size <= 0:
            raise ValueError("max_size phải > 0.")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds phải > 0.")
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        """Lấy giá trị từ cache; trả về `None` nếu không có hoặc đã hết hạn TTL."""
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            created_at, value = entry
            if now - created_at > self.ttl_seconds:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        """Lưu giá trị vào cache, tự động loại bỏ mục cũ nhất nếu vượt `max_size`."""
        now = time.monotonic()
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (now, value)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        """Xóa toàn bộ bộ nhớ đệm."""
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, int]:
        """Thống kê trạng thái cache (không chứa bất kỳ dữ liệu bệnh nhân nào)."""
        with self._lock:
            return {
                "size": len(self._store),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
            }
