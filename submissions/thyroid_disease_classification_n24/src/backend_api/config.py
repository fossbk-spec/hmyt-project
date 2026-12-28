"""Cấu hình tập trung cho FastAPI Backend (`backend_api/`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class APIConfig:
    """Cấu hình máy chủ FastAPI, CORS, Cache LRU và Ollama."""

    host: str = "127.0.0.1"
    port: int = 8000

    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "null",
    )
    allow_private_network: bool = True

    cache_max_size: int = 500
    cache_ttl_seconds: int = 1800  # 30 phút

    ollama_keep_alive: int = -1
    ml_feature_set: str = "TH2"
    ml_model_name: str = "hist_gradient_boosting"

    # Provider for Cloud LLM (groq, gemini, mock)
    CLOUD_LLM_PROVIDER: str = "gemini"  # default to Gemini free tier
    # Set to "mock" for testing without external calls
    # Alternatively, use "gemini" if free tier available
