"""Ứng dụng FastAPI độc lập cho hệ thống Thyroid-CDSS.

Cung cấp:
- `GET /api/v1/health`: kiểm tra trạng thái RuleEngine, ML, RAG, Ollama và Cache.
- `POST /api/v1/analyze`: phân tích đồng bộ (Rule C5.0 + ML + Consistency + RAG + Explanation).
- `POST /api/v1/explain/stream`: stream diễn giải dạng SSE (Sentence Buffering + Validation).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Generator, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend_api.cache import LRUCacheWithTTL, compute_cache_key
from backend_api.config import APIConfig
from backend_api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ChatStreamRequest,
    CitationSchema,
    ConsistencySchema,
    MLResultSchema,
    RAGEvidenceSchema,
    RuleResultSchema,
    TriggeredRuleDetail,
)
from llm.explainer import ThyroidExplainer
from llm.schemas import ConsistencyInput
from machine_learning.inference import MLPrediction, ThyroidMLPredictor
from rag.knowledge_base import KnowledgeBase
from rule_based.rule_engine import RuleEngine, RulePrediction

logger = logging.getLogger(__name__)

_CLASS_DISPLAY_MAP: dict[str, str] = {
    "primary": "Suy giáp nguyên phát (Primary Hypothyroidism)",
    "compensated": "Suy giáp bù / cận lâm sàng (Compensated Hypothyroidism)",
    "negative": "Bình giáp / Không suy giáp (Euthyroid / Negative)",
    "secondary": "Suy giáp thứ phát (Secondary Hypothyroidism)",
}

# Mô tả điều kiện chuẩn xác cho 9 quy tắc C5.0 (Rule 2: TSH > 6.0 AND FTI <= 65.0)
_RULE_CONDITION_SUMMARIES: dict[int, str] = {
    1: "thyroid surgery == 'f' AND TSH > 6.0 AND TT4 <= 37.0",
    2: "TSH > 6.0 AND FTI <= 65.0",
    3: "on thyroxine == 'f' AND thyroid surgery == 'f' AND TSH > 6.0 AND TT4 <= 153.0 AND FTI > 65.0",
    4: "thyroid surgery == 'f' AND TSH > 6.0 AND TSH <= 22.0 AND T3 <= 2.3 AND TT4 > 61.0",
    5: "TSH <= 6.0",
    6: "on thyroxine == 't' AND FTI > 65.0",
    7: "TT4 > 153.0",
    8: "TSH <= 22.0 AND T3 > 2.3 AND TT4 > 61.0",
    9: "thyroid surgery == 't'",
}


class _RuntimeState:
    def __init__(self, config: APIConfig) -> None:
        self.config = config
        self.cache = LRUCacheWithTTL(
            max_size=config.cache_max_size,
            ttl_seconds=config.cache_ttl_seconds,
        )
        self.rule_engine = RuleEngine()
        self.knowledge_base = KnowledgeBase()
        self.explainer = ThyroidExplainer(knowledge_base=self.knowledge_base)
        self.ml_predictor: Optional[ThyroidMLPredictor] = None
        try:
            self.ml_predictor = ThyroidMLPredictor(
                feature_set=config.ml_feature_set,  # type: ignore[arg-type]
                model_name=config.ml_model_name,  # type: ignore[arg-type]
            )
        except Exception as exc:
            logger.warning("Không thể tải mô hình ML khi khởi động: %s", exc)

        rules_path = Path(__file__).resolve().parent.parent / "rule_based" / "c5_original_rules.json"
        self.ruleset_hash = hashlib.sha256(rules_path.read_bytes()).hexdigest()[:16]
        self.model_ver = f"{config.ml_feature_set}:{config.ml_model_name}"
        self.rag_ver = f"chunks:{self.knowledge_base.count()}"


def _format_rule_result(rule_pred: RulePrediction) -> RuleResultSchema:
    details = [
        TriggeredRuleDetail(
            rule_id=int(r["rule_id"]),
            target_class=str(r["target_class"]),
            confidence=float(r["confidence"]),
            condition_summary=_RULE_CONDITION_SUMMARIES.get(int(r["rule_id"]), ""),
        )
        for r in rule_pred.triggered_rules
    ]
    return RuleResultSchema(
        predicted_class=rule_pred.predicted_class,
        class_display_name=_CLASS_DISPLAY_MAP.get(
            rule_pred.predicted_class, rule_pred.predicted_class
        ),
        is_default=rule_pred.is_default,
        triggered_rule_ids=list(rule_pred.triggered_rule_ids),
        triggered_rules=details,
        class_scores={k: round(float(v), 6) for k, v in rule_pred.class_scores.items()},
        has_conflict=rule_pred.has_conflict,
        clinical_alert=rule_pred.clinical_alert,
        evidence_status=rule_pred.evidence_status,
    )


def _evaluate_consistency(
    rule_pred: RulePrediction,
    ml_pred: Optional[MLPrediction],
) -> tuple[ConsistencySchema, Optional[ConsistencyInput]]:
    if ml_pred is None:
        return (
            ConsistencySchema(
                status="UNVERIFIED",
                is_agreement=None,
                reason="Mô hình Machine Learning chưa sẵn sàng để đối chiếu.",
            ),
            None,
        )

    shap_pairs = tuple(
        (
            str(item["feature"]),
            float(
                item["signed_shap"]
                if item.get("signed_shap") is not None
                else item["importance"]
                if item.get("importance") is not None
                else 0.0
            ),
        )
        for item in (ml_pred.top_features or [])
        if item.get("signed_shap") is not None or item.get("importance") is not None
    )

    if rule_pred.is_default and len(rule_pred.missing_attributes) > 0:
        ci = ConsistencyInput(
            ml_predicted_class=ml_pred.predicted_class,
            ml_confidence=max(ml_pred.probabilities.values()) if ml_pred.probabilities else None,
            is_agreement=None,
            shap_top_features=shap_pairs,
            status="UNVERIFIED",
        )
        return (
            ConsistencySchema(
                status="UNVERIFIED",
                is_agreement=None,
                reason="Rule Engine rơi vào default fallback do thiếu xét nghiệm đầu vào.",
            ),
            ci,
        )

    is_agree = ml_pred.predicted_class == rule_pred.predicted_class
    status = "AGREEMENT" if is_agree else "DISAGREEMENT"
    reason = (
        f"Rule Engine và ML ({ml_pred.model_name}) đồng thuận lớp '{ml_pred.predicted_class}'."
        if is_agree
        else f"Bất đồng: Rule Engine='{rule_pred.predicted_class}' vs ML='{ml_pred.predicted_class}'."
    )
    ci = ConsistencyInput(
        ml_predicted_class=ml_pred.predicted_class,
        ml_confidence=max(ml_pred.probabilities.values()) if ml_pred.probabilities else None,
        is_agreement=is_agree,
        shap_top_features=shap_pairs,
        status=status,
    )
    return ConsistencySchema(status=status, is_agreement=is_agree, reason=reason), ci  # type: ignore[arg-type]


def _format_ml_result(ml_pred: Optional[MLPrediction], config: APIConfig) -> MLResultSchema:
    if ml_pred is None:
        return MLResultSchema(
            model_name=config.ml_model_name,
            feature_set=config.ml_feature_set,
            available=False,
        )
    return MLResultSchema(
        predicted_class=ml_pred.predicted_class,
        predicted_class_full=ml_pred.predicted_class_full,
        probabilities=ml_pred.probabilities,
        top_features=ml_pred.top_features,
        model_name=ml_pred.model_name,
        feature_set=ml_pred.feature_set,
        available=True,
        xai_method=getattr(ml_pred, "xai_method", "TreeSHAP"),
        explained_class=getattr(ml_pred, "explained_class", None),
        expected_value=getattr(ml_pred, "expected_value", None),
        decision_value=getattr(ml_pred, "decision_value", None),
        additivity_residual=getattr(ml_pred, "additivity_residual", None),
        is_additive=getattr(ml_pred, "is_additive", True),
        xai_status=getattr(ml_pred, "xai_status", "AVAILABLE"),
    )


def create_app(config: Optional[APIConfig] = None) -> FastAPI:
    """Tạo và cấu hình ứng dụng FastAPI kèm lifespan preloading."""
    cfg = config or APIConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = _RuntimeState(cfg)
        yield

    app = FastAPI(
        title="Thyroid-CDSS API",
        version="2.0.0",
        description="Hệ thống hỗ trợ quyết định lâm sàng bệnh lý suy giáp (Rule C5.0 + ML + RAG + LLM)",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_private_network_header(request: Request, call_next):
        response = await call_next(request)
        if cfg.allow_private_network:
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    def _get_runtime(request: Request) -> _RuntimeState:
        if not hasattr(request.app.state, "runtime"):
            request.app.state.runtime = _RuntimeState(cfg)
        return request.app.state.runtime

    @app.get("/api/v1/health")
    def health_check(request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        ollama_ok = rt.explainer.ollama_client.is_available()
        gemini_client = rt.explainer._get_cloud_client("gemini")
        gemini_ok = gemini_client.is_available()
        active_provider = (
            rt.explainer.config.cloud_provider
            if gemini_ok
            else ("ollama" if ollama_ok else "template")
        )
        active_model = (
            rt.explainer.config.cloud_model_gemini
            if active_provider == "gemini"
            else (rt.explainer.config.model_name if active_provider == "ollama" else "template-c5.0")
        )
        return {
            "status": "OK",
            "rule_engine": {
                "status": "ONLINE" if len(rt.rule_engine.rules) == 9 else "ERROR",
                "rules_loaded": len(rt.rule_engine.rules),
                "ruleset_hash": rt.ruleset_hash,
            },
            "machine_learning": {
                "status": "ONLINE" if rt.ml_predictor is not None else "NOT_READY",
                "model_ver": rt.model_ver,
            },
            "rag": {
                "status": "ONLINE" if rt.knowledge_base.count() > 0 else "EMPTY",
                "chunks_indexed": rt.knowledge_base.count(),
            },
            "llm": {
                "status": "ONLINE" if (gemini_ok or ollama_ok) else "TEMPLATE_FALLBACK",
                "active_provider": active_provider,
                "model": active_model,
                "cloud_provider": rt.explainer.config.cloud_provider,
                "is_cloud_available": gemini_ok,
            },
            "gemini": {
                "status": "ONLINE" if gemini_ok else "OFFLINE",
                "model": rt.explainer.config.cloud_model_gemini,
                "available": gemini_ok,
            },
            "ollama": {
                "status": "ONLINE" if ollama_ok else "OFFLINE_TEMPLATE_FALLBACK",
                "models": rt.explainer.ollama_client.list_models() if ollama_ok else [],
                "keep_alive": cfg.ollama_keep_alive,
            },
            "cache": rt.cache.stats(),
        }

    @app.get("/api/v1/quota/status")
    def quota_status(request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        status = rt.explainer.quota_manager.get_status()
        return {
            **status,
            "active_provider": rt.explainer.config.cloud_provider,
            "groq_configured": bool(rt.explainer.config.groq_api_key),
            "gemini_configured": bool(rt.explainer.config.gemini_api_key),
            "response_cache": rt.explainer.response_cache.stats(),
        }

    @app.post("/api/v1/analyze", response_model=AnalyzeResponse)
    def analyze(payload: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        t0 = time.perf_counter()
        rt = _get_runtime(request)
        analysis_id = payload.analysis_id or str(uuid.uuid4())
        features = payload.to_features_dict()

        effective_mode = payload.explanation_mode

        cache_key = compute_cache_key(
            features=features,
            model_ver=rt.model_ver,
            ruleset_hash=rt.ruleset_hash,
            rag_ver=rt.rag_ver,
            explanation_mode=effective_mode,
            user_question=payload.user_question,
        )
        cached: Optional[AnalyzeResponse] = rt.cache.get(cache_key)
        if cached is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached.model_copy(
                update={"analysis_id": analysis_id, "cache_hit": True, "latency_ms": latency_ms}
            )

        rule_pred = rt.rule_engine.predict(features)
        ml_pred = rt.ml_predictor.predict(features) if rt.ml_predictor is not None else None
        consistency_schema, consistency_input = _evaluate_consistency(rule_pred, ml_pred)

        explanation_res = rt.explainer.explain(
            patient_features=features,
            rule_prediction=rule_pred,
            consistency_result=consistency_input,
            user_question=payload.user_question,
            override_mode=effective_mode,
            provider=payload.provider,
        )

        rag_hits = rt.knowledge_base.retrieve_evidence(
            query=payload.user_question
            or f"Hypothyroidism {rule_pred.predicted_class} interpretation TSH FTI",
            rule_ids=list(rule_pred.triggered_rule_ids) or None,
            predicted_class=rule_pred.predicted_class,
            top_k=5,
        )

        citations = [
            CitationSchema(
                title=c.source_title,
                text=c.citation_text,
                doi_or_url=c.doi_or_url,
                section=c.section,
            )
            for c in explanation_res.citations
        ]
        rag_evidences = [
            RAGEvidenceSchema(
                chunk_id=h.chunk_id,
                score=h.score,
                source_document=str(h.metadata.get("source_document", "")),
                section=str(h.metadata.get("section", "")),
                content=h.content,
                citations=h.citations,
            )
            for h in rag_hits
        ]

        is_secondary_alert = rule_pred.clinical_alert == "SUSPECT_SECONDARY_HYPOTHYROID"
        final_assessment = (
            "Nghi ngờ suy giáp trung ương — Cần đánh giá thêm"
            if is_secondary_alert
            else _CLASS_DISPLAY_MAP.get(rule_pred.predicted_class, rule_pred.predicted_class)
        )
        out_of_scope_note = (
            "Bệnh lý suy giáp thứ phát / trung ương nằm ngoài phạm vi phân loại (Out-of-Scope) của mô hình 3 lớp Allhypo. "
            "Thuật toán C5.0 Rule #5 chỉ kiểm tra TSH <= 6.0 nên xếp ca bệnh vào nhóm negative; "
            "cơ chế Clinical Safety Override (DEC-004) ghi nhận nồng độ hormone giáp giảm bất thường "
            "(TT4 <= 61.0 nmol/L hoặc FTI <= 65.0) khi TSH không tăng để khuyến nghị đánh giá chuyên sâu trục tuyến yên - dưới đồi."
            if is_secondary_alert
            else None
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp = AnalyzeResponse(
            analysis_id=analysis_id,
            cache_hit=False,
            latency_ms=latency_ms,
            features_snapshot=features,
            rule_based=_format_rule_result(rule_pred),
            machine_learning=_format_ml_result(ml_pred, cfg),
            consistency=consistency_schema,
            generation_mode=explanation_res.generation_mode,
            explanation_markdown=explanation_res.explanation_markdown,
            structured_sections=explanation_res.structured_sections,
            citations=citations,
            rag_evidences=rag_evidences,
            is_valid_validation=explanation_res.validation_report.is_valid,
            validation_details={
                "messages": list(explanation_res.validation_report.details),
                "label_consistent": explanation_res.validation_report.label_consistent,
                "hallucinated_citations": list(explanation_res.validation_report.hallucinated_citations),
            },
            final_clinical_assessment=final_assessment,
            safety_override=is_secondary_alert,
            out_of_scope_note=out_of_scope_note,
        )
        rt.cache.set(cache_key, resp)
        return resp

    @app.post("/api/v1/explain/stream")
    def explain_stream(payload: AnalyzeRequest, request: Request) -> StreamingResponse:
        rt = _get_runtime(request)
        analysis_id = payload.analysis_id or str(uuid.uuid4())
        features = payload.to_features_dict()

        rule_pred = rt.rule_engine.predict(features)
        ml_pred = rt.ml_predictor.predict(features) if rt.ml_predictor is not None else None
        consistency_schema, consistency_input = _evaluate_consistency(rule_pred, ml_pred)

        initial_res, token_gen = rt.explainer.explain_stream(
            patient_features=features,
            rule_prediction=rule_pred,
            consistency_result=consistency_input,
            user_question=payload.user_question,
            override_mode=payload.explanation_mode,
            provider=payload.provider,
        )

        def _sse_format(event_name: str, data: dict[str, Any]) -> str:
            body = json.dumps({"event": event_name, "analysis_id": analysis_id, "data": data}, ensure_ascii=False)
            return f"event: {event_name}\ndata: {body}\n\n"

        is_secondary_alert = rule_pred.clinical_alert == "SUSPECT_SECONDARY_HYPOTHYROID"
        final_assessment = (
            "Nghi ngờ suy giáp trung ương — Cần đánh giá thêm"
            if is_secondary_alert
            else _CLASS_DISPLAY_MAP.get(rule_pred.predicted_class, rule_pred.predicted_class)
        )
        out_of_scope_note = (
            "Bệnh lý suy giáp thứ phát / trung ương nằm ngoài phạm vi phân loại (Out-of-Scope) của mô hình 3 lớp Allhypo. "
            "Thuật toán C5.0 Rule #5 chỉ kiểm tra TSH <= 6.0 nên xếp ca bệnh vào nhóm negative; "
            "cơ chế Clinical Safety Override (DEC-004) ghi nhận nồng độ hormone giáp giảm bất thường "
            "(TT4 <= 61.0 nmol/L hoặc FTI <= 65.0) khi TSH không tăng để khuyến nghị đánh giá chuyên sâu trục tuyến yên - dưới đồi."
            if is_secondary_alert
            else None
        )

        def _event_generator() -> Generator[str, None, None]:
            meta_payload = {
                "generation_mode": initial_res.generation_mode,
                "rule_based": _format_rule_result(rule_pred).model_dump(),
                "machine_learning": _format_ml_result(ml_pred, cfg).model_dump(),
                "consistency": consistency_schema.model_dump(),
                "final_clinical_assessment": final_assessment,
                "safety_override": is_secondary_alert,
                "out_of_scope_note": out_of_scope_note,
                "citations": [
                    {
                        "title": c.source_title,
                        "text": c.citation_text,
                        "doi_or_url": c.doi_or_url,
                        "section": c.section,
                    }
                    for c in initial_res.citations
                ],
            }
            yield _sse_format("meta", meta_payload)

            sentence_buf = ""
            full_chunks: list[str] = []
            try:
                for token in token_gen:
                    sentence_buf += token
                    full_chunks.append(token)
                    # Sentence buffering: phát khi gặp dấu kết câu hoặc đủ 120 ký tự
                    if any(sentence_buf.endswith(sep) for sep in (".", "!", "?", "\n")) or len(sentence_buf) >= 120:
                        yield _sse_format("chunk", {"text": sentence_buf})
                        sentence_buf = ""

                if sentence_buf:
                    yield _sse_format("chunk", {"text": sentence_buf})

                full_text = "".join(full_chunks)
                yield _sse_format(
                    "done",
                    {
                        "generation_mode": initial_res.generation_mode,
                        "is_valid_validation": initial_res.validation_report.is_valid,
                        "validation_details": {
                            "messages": list(initial_res.validation_report.details),
                            "label_consistent": initial_res.validation_report.label_consistent,
                        },
                        "quota_status": rt.explainer.quota_manager.get_status(),
                        "full_text": full_text,
                    },
                )
            except Exception as exc:
                yield _sse_format("error", {"message": str(exc)})

        return StreamingResponse(_event_generator(), media_type="text/event-stream")

    @app.post("/api/v1/chat/stream")
    def chat_stream_endpoint(payload: ChatStreamRequest, request: Request) -> StreamingResponse:
        """Endpoint chuyên biệt cho hỏi đáp hội thoại follow-up (không sinh lại 5 phần báo cáo)."""
        rt = _get_runtime(request)
        analysis_id = payload.analysis_id or str(uuid.uuid4())
        features = payload.to_features_dict()

        rule_pred = rt.rule_engine.predict(features)
        ml_pred = rt.ml_predictor.predict(features) if rt.ml_predictor is not None else None
        _, consistency_input = _evaluate_consistency(rule_pred, ml_pred)

        initial_res, token_gen = rt.explainer.chat_stream(
            patient_features=features,
            rule_prediction=rule_pred,
            consistency_result=consistency_input,
            user_question=payload.user_question,
            chat_history=payload.chat_history,
            override_mode=payload.explanation_mode,
            provider=payload.provider,
        )

        def _sse_format(event_name: str, data: dict[str, Any]) -> str:
            body = json.dumps({"event": event_name, "analysis_id": analysis_id, "data": data}, ensure_ascii=False)
            return f"event: {event_name}\ndata: {body}\n\n"

        def _event_generator() -> Generator[str, None, None]:
            meta_payload = {
                "generation_mode": initial_res.generation_mode,
                "citations": [
                    {
                        "title": c.source_title,
                        "text": c.citation_text,
                        "doi_or_url": c.doi_or_url,
                        "section": c.section,
                    }
                    for c in initial_res.citations
                ],
            }
            yield _sse_format("meta", meta_payload)

            full_chunks: list[str] = []
            try:
                for token in token_gen:
                    full_chunks.append(token)
                    yield _sse_format("chunk", {"text": token})

                full_text = "".join(full_chunks)
                yield _sse_format(
                    "done",
                    {
                        "generation_mode": initial_res.generation_mode,
                        "full_text": full_text,
                    },
                )
            except Exception as exc:
                yield _sse_format("error", {"message": str(exc)})

        return StreamingResponse(_event_generator(), media_type="text/event-stream")

    frontend_dir = Path(__file__).resolve().parent.parent / "frontend_v2"
    if frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
