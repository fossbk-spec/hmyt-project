"""Khởi tạo module LLM cho dự án Thyroid-CDSS.

Cung cấp các lớp và hàm chính để sinh giải thích kết quả phân loại:
- ThyroidExplainer: Bộ điều phối trung tâm.
- TemplateExplainer: Bộ sinh diễn giải tất định (0 token).
- OllamaClient: Bộ kết nối Ollama cục bộ.
- ResponseValidator: Bộ hậu kiểm chống bịa đặt nhãn và DOI.
- ContextBuilder: Bộ tổng hợp dữ liệu bệnh nhân, suy luận và RAG.
- LLMConfig: Cấu hình hoạt động.
"""

from __future__ import annotations

from llm.config import LLMConfig, LLMMode
from llm.context_builder import ContextBuilder
from llm.explainer import ThyroidExplainer
from llm.ollama_client import OllamaClient
from llm.prompt_templates import SYSTEM_PROMPT, build_user_prompt
from llm.response_validator import ResponseValidator
from llm.schemas import (
    CitationSource,
    ConsistencyInput,
    ExplanationResult,
    PromptContext,
    ValidationReport,
)
from llm.template_explainer import TemplateExplainer

__all__ = [
    "LLMConfig",
    "LLMMode",
    "ContextBuilder",
    "ThyroidExplainer",
    "TemplateExplainer",
    "OllamaClient",
    "ResponseValidator",
    "SYSTEM_PROMPT",
    "build_user_prompt",
    "CitationSource",
    "ConsistencyInput",
    "PromptContext",
    "ValidationReport",
    "ExplanationResult",
]
