"""Cấu hình cho module LLM (`llm/config.py`), hỗ trợ Cloud Free Tier (Groq/Gemini) và Template."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

LLMMode = Literal["template", "ollama", "auto", "cloud", "groq", "gemini", "mock"]
CloudProvider = Literal["groq", "gemini", "mock", "template"]


@dataclass(frozen=True)
class LLMConfig:
    """Cấu hình hoạt động cho tầng sinh diễn giải LLM."""

    mode: LLMMode = "auto"
    ollama_base_url: str = "http://localhost:11434"
    model_name: str = "qwen2.5:3b"
    temperature: float = 0.1
    top_p: float = 0.9
    max_tokens: int = 768
    request_timeout: float = 30.0
    rag_top_k: int = 2
    include_rag_references: bool = False
    num_gpu: int = 0

    # Cấu hình Cloud LLM Free Tier
    cloud_provider: CloudProvider = "gemini"
    cloud_model_groq: str = "llama-3.3-70b-versatile"
    cloud_model_gemini: str = "gemini-3.1-flash-lite"
    daily_token_budget: int = 150_000
    max_output_tokens: int = 1024
    use_mock: bool = False
    groq_api_key: str = ""
    gemini_api_key: str = ""

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Khởi tạo cấu hình từ biến môi trường (ưu tiên linh hoạt và an toàn)."""
        use_ollama_env = os.getenv("USE_OLLAMA", "").strip().lower()
        if use_ollama_env in {"1", "true", "yes"}:
            default_mode: LLMMode = "ollama"
        elif use_ollama_env in {"0", "false", "no"}:
            default_mode = "template"
        else:
            default_mode = "auto"

        mode_str = os.getenv("LLM_MODE", default_mode).strip().lower()
        if mode_str not in {"template", "ollama", "auto", "cloud", "groq", "gemini", "mock"}:
            mode_str = "auto"

        cloud_provider_str = (
            os.getenv("CLOUD_PROVIDER")
            or os.getenv("CLOUD_LLM_PROVIDER")
            or "gemini"
        ).strip().lower()
        if cloud_provider_str not in {"groq", "gemini", "mock", "template"}:
            cloud_provider_str = "gemini"

        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        model = os.getenv("LLM_MODEL", "qwen2.5:3b").strip()
        gemini_model = os.getenv("CLOUD_MODEL_GEMINI", "gemini-3.1-flash-lite").strip()
        groq_model = os.getenv("CLOUD_MODEL_GROQ", "llama-3.3-70b-versatile").strip()
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        use_mock = os.getenv("LLM_USE_MOCK", "").strip().lower() in {"1", "true", "yes"}

        try:
            temp = float(os.getenv("LLM_TEMPERATURE", "0.1"))
        except ValueError:
            temp = 0.1

        try:
            timeout = float(os.getenv("LLM_TIMEOUT", "30.0"))
        except ValueError:
            timeout = 30.0

        try:
            budget = int(os.getenv("DAILY_TOKEN_BUDGET", "150000"))
        except ValueError:
            budget = 150_000

        try:
            max_out = int(os.getenv("MAX_OUTPUT_TOKENS", "768"))
        except ValueError:
            max_out = 768

        try:
            num_gpu = int(os.getenv("OLLAMA_NUM_GPU", "0"))
        except ValueError:
            num_gpu = 0

        return cls(
            mode=mode_str,  # type: ignore[arg-type]
            ollama_base_url=ollama_url,
            model_name=model,
            temperature=temp,
            request_timeout=timeout,
            num_gpu=num_gpu,
            cloud_provider=cloud_provider_str,  # type: ignore[arg-type]
            cloud_model_groq=groq_model,
            cloud_model_gemini=gemini_model,
            daily_token_budget=budget,
            max_output_tokens=max_out,
            use_mock=use_mock,
            groq_api_key=groq_key,
            gemini_api_key=gemini_key,
        )
