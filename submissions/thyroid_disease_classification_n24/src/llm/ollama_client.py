"""Ollama Client: Giao tiếp với Ollama HTTP API chạy cục bộ (local LLM).

Hỗ trợ kiểm tra trạng thái hoạt động (is_available), liệt kê mô hình và sinh phản hồi
với cơ chế bắt lỗi timeout/kết nối an toàn, không làm crash ứng dụng.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Generator, Optional

import httpx

from llm.config import LLMConfig

logger = logging.getLogger(__name__)


class OllamaClient:
    """Client giao tiếp với Ollama qua giao thức HTTP REST."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()
        self.base_url = self.config.ollama_base_url.rstrip("/")
        self.model_name = self.config.model_name
        self.timeout = self.config.request_timeout

    def is_available(self, timeout: float = 2.0) -> bool:
        """Kiểm tra dịch vụ Ollama có đang chạy trên máy cục bộ hay không."""
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    def list_models(self, timeout: float = 3.0) -> list[str]:
        """Lấy danh sách các mô hình đã tải về trong Ollama cục bộ."""
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                if resp.status_code == 200:
                    data = resp.json()
                    models = data.get("models", [])
                    return [m.get("name", "") for m in models if "name" in m]
                return []
        except Exception as e:
            logger.warning(f"Không lấy được danh sách mô hình từ Ollama: {e}")
            return []

    def has_model(self, model_name: Optional[str] = None) -> bool:
        """Kiểm tra mô hình cụ thể (ví dụ qwen2.5:3b) đã được cài đặt hay chưa."""
        target = model_name or self.model_name
        models = self.list_models()
        # So khớp cả exact và prefix (ví dụ 'qwen2.5:3b' hoặc 'qwen2.5:3b-instruct')
        return any(target in m for m in models)

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Gửi prompt tới Ollama API `/api/chat` và nhận câu trả lời dạng chuỗi."""
        temp = temperature if temperature is not None else self.config.temperature
        max_t = max_tokens if max_tokens is not None else self.config.max_tokens

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temp,
                "top_p": self.config.top_p,
                "num_predict": max_t,
                "num_gpu": getattr(self.config, "num_gpu", 0),
            },
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                if resp.status_code != 200:
                    try:
                        err_json = resp.json()
                        err_msg = err_json.get("error", resp.text)
                    except Exception:
                        err_msg = resp.text
                    
                    # Nếu lỗi do GPU/CUDA và chưa chạy CPU, tự động retry sang CPU
                    if ("cuda" in err_msg.lower() or "0xc0000409" in err_msg) and payload["options"]["num_gpu"] != 0:
                        logger.warning(f"Ollama GPU gặp lỗi ({err_msg}). Tự động chuyển sang chế độ CPU (num_gpu=0)...")
                        payload["options"]["num_gpu"] = 0
                        resp = client.post(f"{self.base_url}/api/chat", json=payload)
                        resp.raise_for_status()
                    else:
                        raise RuntimeError(f"Ollama trả về mã lỗi {resp.status_code}: {err_msg}")

                data = resp.json()
                msg = data.get("message", {})
                content = msg.get("content", "").strip()
                if not content:
                    raise ValueError("Ollama trả về nội dung rỗng.")
                return content
        except httpx.TimeoutException as e:
            raise TimeoutError(f"Quá thời gian chờ phản hồi từ Ollama ({self.timeout}s): {e}") from e
        except httpx.ConnectError as e:
            raise ConnectionError(f"Không thể kết nối tới máy chủ Ollama tại {self.base_url}: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Lỗi khi gọi Ollama API: {e}") from e

    def stream_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """Gửi prompt tới Ollama API `/api/chat` và stream các token trả về dạng Generator."""
        temp = temperature if temperature is not None else self.config.temperature
        max_t = max_tokens if max_tokens is not None else self.config.max_tokens

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "options": {
                "temperature": temp,
                "top_p": self.config.top_p,
                "num_predict": max_t,
                "num_gpu": getattr(self.config, "num_gpu", 0),
            },
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    if resp.status_code != 200:
                        raise RuntimeError(f"Ollama stream trả về mã lỗi {resp.status_code}: {resp.text}")
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
        except httpx.TimeoutException as e:
            raise TimeoutError(f"Quá thời gian chờ phản hồi từ Ollama ({self.timeout}s): {e}") from e
        except httpx.ConnectError as e:
            raise ConnectionError(f"Không thể kết nối tới máy chủ Ollama tại {self.base_url}: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Lỗi khi stream Ollama API: {e}") from e
