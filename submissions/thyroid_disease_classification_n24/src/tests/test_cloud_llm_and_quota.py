"""Kiểm thử độc lập Cloud LLM Free Tier (Groq/Gemini/Mock), QuotaManager,
ResponseCache, ContextCompressor, xử lý lỗi HTTP 429/mất mạng và endpoint FastAPI.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend_api.config import APIConfig
from backend_api.main import create_app
from llm.cloud_client import (
    CloudAPIError,
    GeminiClient,
    GroqClient,
    MockCloudClient,
    RateLimitError,
)
from llm.config import LLMConfig
from llm.context_compressor import ContextCompressor
from llm.explainer import ThyroidExplainer
from llm.prompt_templates import build_user_prompt
from llm.quota_manager import QuotaManager
from llm.response_cache import ResponseCache
from llm.schemas import PromptContext
from rule_based.rule_engine import RuleEngine


class _FakeResponse:
    def __init__(self, status_code: int, text: str = "", json_data: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self._json_data = json_data or {}

    def json(self) -> dict[str, Any]:
        return self._json_data


class _FakeStreamResponse:
    def __init__(self, status_code: int, lines: list[str] | None = None) -> None:
        self.status_code = status_code
        self._lines = lines or []

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def iter_lines(self) -> Any:
        yield from self._lines


class TestCloudLLMAndQuota(unittest.TestCase):
    """Kiểm thử độc lập tầng tối ưu Cloud LLM Free Tier và FastAPI quota endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RuleEngine()
        cls.sample_patient = {
            "age": 60,
            "sex": "F",
            "thyroid_surgery": "f",
            "on_thyroxine": "f",
            "TSH": 85.0,
            "TT4": 25.0,
            "FTI": 26.3,
            "T3": 0.7,
            "T4U": 0.95,
        }
        cls.sample_rule_pred = cls.engine.predict(cls.sample_patient)

    def test_quota_manager_budget_lock_and_daily_reset(self) -> None:
        """QuotaManager khóa khi vượt 150.000 tokens/ngày và tự reset khi sang ngày mới."""
        with tempfile.TemporaryDirectory() as tmpdir:
            usage_path = Path(tmpdir) / "quota_usage.json"
            qm = QuotaManager(usage_file=usage_path, daily_token_budget=150_000)

            self.assertTrue(qm.can_consume(350))
            status0 = qm.get_status()
            self.assertEqual(status0["daily_token_budget"], 150_000)
            self.assertEqual(status0["total_tokens"], 0)
            self.assertFalse(status0["is_exhausted"])

            # Nạp đủ 150.000 tokens -> khóa ngay
            status1 = qm.record_usage("groq", "llama-3.3-70b-versatile", 100_000, 50_000)
            self.assertEqual(status1["total_tokens"], 150_000)
            self.assertEqual(status1["remaining_tokens"], 0)
            self.assertEqual(status1["total_requests"], 1)
            self.assertEqual(status1["usage_pct"], 100.0)
            self.assertTrue(status1["is_exhausted"])
            self.assertFalse(qm.can_consume(0))
            self.assertFalse(qm.can_consume(1))

            # Tải lại từ đĩa cùng ngày -> giữ nguyên trạng thái khóa
            qm_reloaded = QuotaManager(usage_file=usage_path, daily_token_budget=150_000)
            self.assertTrue(qm_reloaded.get_status()["is_exhausted"])
            self.assertFalse(qm_reloaded.can_consume(1))

            # Sang ngày mới -> tự động reset về 0
            with patch.object(QuotaManager, "_today_str", return_value="2099-01-02"):
                self.assertTrue(qm.can_consume(350))
                status_reset = qm.get_status()
                self.assertEqual(status_reset["date"], "2099-01-02")
                self.assertEqual(status_reset["total_tokens"], 0)
                self.assertEqual(status_reset["total_requests"], 0)
                self.assertFalse(status_reset["is_exhausted"])

    def test_response_cache_hit_miss_and_ttl(self) -> None:
        """ResponseCache kiểm tra đúng khóa SHA-256, hit/miss và hết hạn TTL."""
        cache = ResponseCache(max_size=10, ttl_seconds=60)
        key1 = ResponseCache.compute_key(
            features={"TSH": 85.0, "FTI": 26.3},
            model="groq:llama-3.3-70b-versatile",
            prompt_template_hash="tmpl-v1",
            rag_hash="rag-v1",
            validator_version="v1",
        )
        key2 = ResponseCache.compute_key(
            features={"TSH": 85.0, "FTI": 26.3},
            model="gemini:gemini-2.0-flash",
            prompt_template_hash="tmpl-v1",
            rag_hash="rag-v1",
            validator_version="v1",
        )
        self.assertNotEqual(key1, key2)

        with patch("llm.response_cache.time.monotonic", side_effect=[100.0, 100.0, 120.0, 200.0]):
            self.assertIsNone(cache.get(key1))  # miss tại t=100
            cache.set(key1, "cached_explanation")  # set tại t=100
            self.assertEqual(cache.get(key1), "cached_explanation")  # hit tại t=120
            self.assertIsNone(cache.get(key1))  # hết hạn TTL tại t=200 (200 - 100 > 60)

        stats = cache.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 2)

    def test_context_compressor_reduces_prompt_size(self) -> None:
        """ContextCompressor giới hạn Top-2 chunk, cắt gọn nội dung và lịch sử chat."""
        long_evidences = tuple(
            {
                "chunk_id": f"chunk_{i}",
                "source_file": f"doc_{i}.md",
                "section": "Treatment",
                "content": f"Clinical evidence block {i}. " + ("A" * 700),
                "citations": [f"10.1000/test.{i}"],
            }
            for i in range(5)
        )
        raw_ctx = PromptContext(
            patient_summary="60F, TSH=85.0, FTI=26.3",
            rule_prediction={
                "predicted_class": "primary",
                "triggered_rule_ids": [1, 2],
                "is_default": False,
                "has_conflict": False,
                "clinical_alert": None,
                "class_scores": {"primary": 0.99},
            },
            consistency=None,
            evidence_items=long_evidences,
            allowed_citations=tuple(f"10.1000/test.{i}" for i in range(5)),
            user_question="Giải thích ngắn gọn?",
        )

        compressor = ContextCompressor(max_rag_chunks=2, max_chunk_chars=250, max_history_turns=2)
        compressed_ctx = compressor.compress_context(raw_ctx)

        self.assertEqual(len(compressed_ctx.evidence_items), 2)
        for item in compressed_ctx.evidence_items:
            self.assertLessEqual(len(item["content"]), 253)

        raw_prompt = build_user_prompt(raw_ctx)
        compressed_prompt = build_user_prompt(compressed_ctx)
        self.assertLess(len(compressed_prompt), len(raw_prompt))

        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(8)]
        trimmed_hist = compressor.compress_history(history)
        self.assertEqual(len(trimmed_hist), 4)
        self.assertEqual(trimmed_hist[0]["content"], "msg 4")

    def test_mock_cloud_client_generate_and_stream_zero_tokens(self) -> None:
        """MockCloudClient sinh văn bản và streaming hợp lệ với 0 token tiêu tốn."""
        mock_client = MockCloudClient()
        self.assertTrue(mock_client.is_available())

        resp = mock_client.generate("sys", "Kết luận: primary hypothyroid", max_tokens=350)
        self.assertEqual(resp.input_tokens, 0)
        self.assertEqual(resp.output_tokens, 0)
        self.assertIn("primary", resp.content.lower())

        events = list(mock_client.stream("sys", "Kết luận: primary hypothyroid", max_tokens=350))
        tokens = [e["text"] for e in events if e.get("type") == "token"]
        usages = [e for e in events if e.get("type") == "usage"]
        self.assertGreater(len(tokens), 0)
        self.assertEqual(len(usages), 1)
        self.assertEqual(usages[0]["input_tokens"], 0)
        self.assertEqual(usages[0]["output_tokens"], 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            qm = QuotaManager(usage_file=Path(tmpdir) / "q.json", daily_token_budget=150_000)
            explainer = ThyroidExplainer(
                config=LLMConfig(mode="mock", cloud_provider="mock"),
                quota_manager=qm,
            )
            res = explainer.explain(self.sample_patient, self.sample_rule_pred, override_mode="mock")
            self.assertEqual(res.generation_mode, "cloud:mock")
            self.assertTrue(res.validation_report.is_valid)
            self.assertEqual(qm.get_status()["total_tokens"], 0)

    def test_http_429_and_network_error_fallback_no_retry_storm(self) -> None:
        """Gặp HTTP 429 hoặc mất mạng phải fallback ngay sang TemplateExplainer, không retry dồn dập."""
        with tempfile.TemporaryDirectory() as tmpdir:
            qm = QuotaManager(usage_file=Path(tmpdir) / "q.json", daily_token_budget=150_000)
            cfg = LLMConfig(
                mode="cloud",
                cloud_provider="groq",
                groq_api_key="gsk_test_dummy",
                gemini_api_key="gem_test_dummy",
            )
            explainer = ThyroidExplainer(config=cfg, quota_manager=qm)

            # 1. HTTP 429 trên Groq -> gọi đúng 1 lần, raise RateLimitError ở client và fallback Template ở explainer
            call_count = 0

            class _Http429Client:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    pass

                def __enter__(self) -> _Http429Client:
                    return self

                def __exit__(self, *args: Any) -> None:
                    return None

                def post(self, *args: Any, **kwargs: Any) -> _FakeResponse:
                    nonlocal call_count
                    call_count += 1
                    return _FakeResponse(429, "rate limit")

                def stream(self, *args: Any, **kwargs: Any) -> _FakeStreamResponse:
                    nonlocal call_count
                    call_count += 1
                    return _FakeStreamResponse(429)

            with patch("llm.cloud_client.httpx.Client", _Http429Client):
                with self.assertRaises(RateLimitError):
                    GroqClient(api_key="gsk_test_dummy").generate("sys", "user")
                self.assertEqual(call_count, 1)

                call_count = 0
                res_fb = explainer.explain(self.sample_patient, self.sample_rule_pred, override_mode="groq")
                self.assertEqual(call_count, 1)  # Không retry dồn dập
                self.assertEqual(res_fb.generation_mode, "template_fallback")
                self.assertTrue(res_fb.validation_report.is_valid)
                self.assertIn("429", res_fb.explanation_markdown)
                self.assertEqual(qm.get_status()["total_requests"], 0)

                # Kiểm tra streaming fallback khi HTTP 429
                call_count = 0
                _, gen = explainer.explain_stream(self.sample_patient, self.sample_rule_pred, override_mode="groq")
                streamed = "".join(gen)
                self.assertEqual(call_count, 1)
                self.assertIn("Safe Fallback", streamed)

            # 2. Mất kết nối mạng trên Gemini -> fallback an toàn, 1 lần gọi
            net_calls = 0

            class _ConnectErrClient:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    pass

                def __enter__(self) -> _ConnectErrClient:
                    return self

                def __exit__(self, *args: Any) -> None:
                    return None

                def post(self, *args: Any, **kwargs: Any) -> _FakeResponse:
                    nonlocal net_calls
                    net_calls += 1
                    raise httpx.ConnectError("network unreachable")

            with patch("llm.cloud_client.httpx.Client", _ConnectErrClient):
                with self.assertRaises(CloudAPIError):
                    GeminiClient(api_key="gem_test_dummy").generate("sys", "user")
                self.assertEqual(net_calls, 1)

                net_calls = 0
                res_net = explainer.explain(self.sample_patient, self.sample_rule_pred, override_mode="gemini")
                self.assertEqual(net_calls, 1)
                self.assertEqual(res_net.generation_mode, "template_fallback")
                self.assertTrue(res_net.validation_report.is_valid)

            # 3. Khi đã hết ngân sách quota -> không gọi tới HTTP client nữa
            qm.record_usage("groq", "llama-3.3-70b-versatile", 150_000, 0)
            explainer.response_cache.clear()
            with patch("llm.cloud_client.httpx.Client", _Http429Client):
                call_count = 0
                res_q = explainer.explain(self.sample_patient, self.sample_rule_pred, override_mode="groq")
                self.assertEqual(call_count, 0)
                self.assertEqual(res_q.generation_mode, "template_fallback")

    def test_fastapi_quota_status_and_zero_token_analyze_endpoint(self) -> None:
        """Kiểm tra `GET /api/v1/quota/status`, `/api/v1/analyze` 0 token và stream `mock`."""
        with tempfile.TemporaryDirectory() as tmpdir:
            isolated_qm = QuotaManager(usage_file=Path(tmpdir) / "api_quota.json", daily_token_budget=150_000)
            app = create_app(APIConfig())
            with TestClient(app) as client:
                app.state.runtime.explainer.quota_manager = isolated_qm

                q_resp = client.get("/api/v1/quota/status")
                self.assertEqual(q_resp.status_code, 200)
                q_data = q_resp.json()
                self.assertEqual(q_data["daily_token_budget"], 150_000)
                self.assertEqual(q_data["active_provider"], "groq")
                self.assertIn("groq_configured", q_data)
                self.assertIn("gemini_configured", q_data)
                self.assertIn("response_cache", q_data)

                analyze_payload = {
                    "TSH": 85.0,
                    "TT4": 25.0,
                    "FTI": 26.3,
                    "T3": 0.7,
                    "T4U": 0.95,
                    "age": 60,
                    "sex": "F",
                    "explanation_mode": "auto",
                }
                a_resp = client.post("/api/v1/analyze", json=analyze_payload)
                self.assertEqual(a_resp.status_code, 200)
                a_data = a_resp.json()
                self.assertEqual(a_data["generation_mode"], "template")
                self.assertEqual(isolated_qm.get_status()["total_requests"], 0)
                self.assertEqual(isolated_qm.get_status()["total_tokens"], 0)

                stream_payload = {**analyze_payload, "explanation_mode": "cloud", "provider": "mock"}
                with client.stream("POST", "/api/v1/explain/stream", json=stream_payload) as s_resp:
                    self.assertEqual(s_resp.status_code, 200)
                    events = [
                        json.loads(line[5:].strip())
                        for line in s_resp.iter_lines()
                        if line.startswith("data:")
                    ]
                self.assertEqual(events[0]["event"], "meta")
                self.assertEqual(events[0]["data"]["generation_mode"], "cloud:mock")
                self.assertEqual(events[-1]["event"], "done")
                self.assertIn("quota_status", events[-1]["data"])


if __name__ == "__main__":
    unittest.main()
