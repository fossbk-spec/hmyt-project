"""CDSSService: Tầng điều phối trung tâm giữa RuleEngine, RAG và ThyroidExplainer."""

from __future__ import annotations

import logging
from typing import Any, Generator, Mapping, Optional

from backend.schemas import CDSSResponse, PatientInputRequest
from llm.explainer import ThyroidExplainer
from llm.schemas import ConsistencyInput
from machine_learning.inference import MLPrediction, ThyroidMLPredictor
from rag.knowledge_base import KnowledgeBase
from rule_based.rule_engine import RuleEngine, RulePrediction

logger = logging.getLogger(__name__)

_CLASS_DISPLAY_MAP = {
    "primary": "Suy giáp nguyên phát (Primary Hypothyroidism)",
    "compensated": "Suy giáp bù / cận lâm sàng (Compensated Hypothyroidism)",
    "negative": "Bình giáp / Không suy giáp (Euthyroid / Negative)",
    "secondary": "Suy giáp thứ phát (Secondary Hypothyroidism)",
}


class CDSSService:
    """Service điều phối nghiệp vụ hỗ trợ quyết định lâm sàng bệnh lý tuyến giáp."""

    def __init__(
        self,
        rule_engine: Optional[RuleEngine] = None,
        knowledge_base: Optional[KnowledgeBase] = None,
        explainer: Optional[ThyroidExplainer] = None,
        ml_predictor: Optional[ThyroidMLPredictor] = None,
    ) -> None:
        self.rule_engine = rule_engine or RuleEngine()
        self.knowledge_base = knowledge_base or KnowledgeBase()
        if explainer is not None:
            self.explainer = explainer
            if self.explainer.knowledge_base is None:
                self.explainer.knowledge_base = self.knowledge_base
        else:
            self.explainer = ThyroidExplainer(knowledge_base=self.knowledge_base)
        if ml_predictor is not None:
            self.ml_predictor: Optional[ThyroidMLPredictor] = ml_predictor
        else:
            try:
                self.ml_predictor = ThyroidMLPredictor(
                    feature_set="TH2",
                    model_name="hist_gradient_boosting",
                )
            except FileNotFoundError as exc:
                logger.warning("Không tìm thấy artifact ML, chạy ở chế độ ML_NOT_READY: %s", exc)
                self.ml_predictor = None

    def predict_and_explain(
        self, request: PatientInputRequest | Mapping[str, Any]
    ) -> CDSSResponse:
        """Nhận dữ liệu ca bệnh, thực thi phân loại C5.0, truy xuất RAG và sinh lời giải thích."""
        # 1. Chuẩn hóa đặc trưng đầu vào
        if isinstance(request, PatientInputRequest):
            features = request.to_features_dict()
            mode = request.explanation_mode
            user_question = request.user_question
        else:
            features = dict(request)
            mode = features.get("explanation_mode", "auto")
            user_question = features.get("user_question")

        # Tự động tính FTI nếu có TT4 và T4U nhưng FTI chưa có (theo DEC-004)
        if features.get("FTI") is None:
            tt4 = features.get("TT4")
            t4u = features.get("T4U")
            if tt4 is not None and t4u is not None:
                try:
                    tt4_f = float(tt4)
                    t4u_f = float(t4u)
                    if t4u_f > 0:
                        features["FTI"] = round(tt4_f / t4u_f, 2)
                except (ValueError, TypeError):
                    pass

        # 2. Suy luận bằng Rule Engine C5.0
        rule_pred: RulePrediction = self.rule_engine.predict(features)

        # 2b. Suy luận bằng Machine Learning và đối chiếu tính nhất quán (Consistency Check)
        ml_pred: Optional[MLPrediction] = None
        if self.ml_predictor is not None:
            ml_pred = self.ml_predictor.predict(features)
            ml_conf = float(ml_pred.probabilities.get(ml_pred.predicted_class, 0.0))
            is_agreement = ml_pred.predicted_class == rule_pred.predicted_class
            consistency_status = "AGREEMENT" if is_agreement else "DISAGREEMENT"
            top_feats = tuple(
                (
                    str(item["feature"]),
                    float(item["signed_shap"])
                    if item.get("signed_shap") is not None
                    else float(item["importance"])
                    if item.get("importance") is not None
                    else 0.0,
                )
                for item in ml_pred.top_features
                if item.get("signed_shap") is not None or item.get("importance") is not None
            )
            consistency_input = ConsistencyInput(
                ml_predicted_class=ml_pred.predicted_class,
                ml_confidence=ml_conf,
                is_agreement=is_agreement,
                shap_top_features=top_feats,
                status=consistency_status,
                xai_method=getattr(ml_pred, "xai_method", "TreeSHAP"),
                expected_value=getattr(ml_pred, "expected_value", None),
            )
        else:
            consistency_input = ConsistencyInput(status="ML_NOT_READY")

        # 3. Tổng hợp diễn giải lâm sàng và truy xuất RAG (kèm kết quả đối chiếu ML)
        explanation_res = self.explainer.explain(
            patient_features=features,
            rule_prediction=rule_pred,
            consistency_result=consistency_input,
            user_question=user_question,
            override_mode=mode,
        )

        # 4. Đóng gói citations dạng danh sách từ điển
        citations_list = []
        for c in explanation_res.citations:
            citations_list.append({
                "title": c.source_title,
                "text": c.citation_text,
                "doi_or_url": c.doi_or_url,
                "section": c.section,
            })

        val_report = explanation_res.validation_report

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

        return CDSSResponse(
            predicted_class=rule_pred.predicted_class,
            class_display_name=_CLASS_DISPLAY_MAP.get(rule_pred.predicted_class, rule_pred.predicted_class),
            is_default=rule_pred.is_default,
            triggered_rule_ids=rule_pred.triggered_rule_ids,
            class_scores=rule_pred.class_scores,
            has_conflict=rule_pred.has_conflict,
            clinical_alert=rule_pred.clinical_alert,
            generation_mode=explanation_res.generation_mode,
            explanation_markdown=explanation_res.explanation_markdown,
            structured_sections=explanation_res.structured_sections,
            citations=tuple(citations_list),
            is_valid_validation=val_report.is_valid,
            validation_details=val_report.details,
            ml_predicted_class=ml_pred.predicted_class if ml_pred is not None else None,
            ml_probabilities=dict(ml_pred.probabilities) if ml_pred is not None else {},
            ml_model_name=f"{ml_pred.feature_set}:{ml_pred.model_name}" if ml_pred is not None else None,
            consistency_status=consistency_input.status,
            is_agreement=consistency_input.is_agreement,
            final_clinical_assessment=final_assessment,
            safety_override=is_secondary_alert,
            out_of_scope_note=out_of_scope_note,
            status="SUCCESS",
            message="Phân tích lâm sàng và suy luận thành công.",
        )

    def predict_and_explain_stream(
        self, request: PatientInputRequest | Mapping[str, Any]
    ) -> tuple[CDSSResponse, Generator[str, None, None]]:
        """Thực thi phân loại C5.0, ML, RAG và trả về (CDSSResponse, stream_generator) để stream văn bản."""
        # 1. Chuẩn hóa đặc trưng đầu vào
        if isinstance(request, PatientInputRequest):
            features = request.to_features_dict()
            mode = request.explanation_mode
            user_question = request.user_question
        else:
            features = dict(request)
            mode = features.get("explanation_mode", "auto")
            user_question = features.get("user_question")

        # Tự động tính FTI nếu có TT4 và T4U nhưng FTI chưa có
        if features.get("FTI") is None:
            tt4 = features.get("TT4")
            t4u = features.get("T4U")
            if tt4 is not None and t4u is not None:
                try:
                    tt4_f = float(tt4)
                    t4u_f = float(t4u)
                    if t4u_f > 0:
                        features["FTI"] = round(tt4_f / t4u_f, 2)
                except (ValueError, TypeError):
                    pass

        # 2. Suy luận bằng Rule Engine C5.0
        rule_pred: RulePrediction = self.rule_engine.predict(features)

        # 2b. Suy luận bằng Machine Learning và đối chiếu tính nhất quán
        ml_pred: Optional[MLPrediction] = None
        if self.ml_predictor is not None:
            ml_pred = self.ml_predictor.predict(features)
            ml_conf = float(ml_pred.probabilities.get(ml_pred.predicted_class, 0.0))
            is_agreement = ml_pred.predicted_class == rule_pred.predicted_class
            consistency_status = "AGREEMENT" if is_agreement else "DISAGREEMENT"
            top_feats = tuple(
                (
                    str(item["feature"]),
                    float(item["signed_shap"])
                    if item.get("signed_shap") is not None
                    else float(item["importance"])
                    if item.get("importance") is not None
                    else 0.0,
                )
                for item in ml_pred.top_features
                if item.get("signed_shap") is not None or item.get("importance") is not None
            )
            consistency_input = ConsistencyInput(
                ml_predicted_class=ml_pred.predicted_class,
                ml_confidence=ml_conf,
                is_agreement=is_agreement,
                shap_top_features=top_feats,
                status=consistency_status,
                xai_method=getattr(ml_pred, "xai_method", "TreeSHAP"),
                expected_value=getattr(ml_pred, "expected_value", None),
            )
        else:
            consistency_input = ConsistencyInput(status="ML_NOT_READY")

        # 3. Stream diễn giải lâm sàng
        explanation_res, stream_gen = self.explainer.explain_stream(
            patient_features=features,
            rule_prediction=rule_pred,
            consistency_result=consistency_input,
            user_question=user_question,
            override_mode=mode,
        )

        citations_list = []
        for c in explanation_res.citations:
            citations_list.append({
                "title": c.source_title,
                "text": c.citation_text,
                "doi_or_url": c.doi_or_url,
                "section": c.section,
            })

        val_report = explanation_res.validation_report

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

        response = CDSSResponse(
            predicted_class=rule_pred.predicted_class,
            class_display_name=_CLASS_DISPLAY_MAP.get(rule_pred.predicted_class, rule_pred.predicted_class),
            is_default=rule_pred.is_default,
            triggered_rule_ids=rule_pred.triggered_rule_ids,
            class_scores=rule_pred.class_scores,
            has_conflict=rule_pred.has_conflict,
            clinical_alert=rule_pred.clinical_alert,
            generation_mode=explanation_res.generation_mode,
            explanation_markdown=explanation_res.explanation_markdown,
            structured_sections=explanation_res.structured_sections,
            citations=tuple(citations_list),
            is_valid_validation=val_report.is_valid,
            validation_details=val_report.details,
            ml_predicted_class=ml_pred.predicted_class if ml_pred is not None else None,
            ml_probabilities=dict(ml_pred.probabilities) if ml_pred is not None else {},
            ml_model_name=f"{ml_pred.feature_set}:{ml_pred.model_name}" if ml_pred is not None else None,
            consistency_status=consistency_input.status,
            is_agreement=consistency_input.is_agreement,
            final_clinical_assessment=final_assessment,
            safety_override=is_secondary_alert,
            out_of_scope_note=out_of_scope_note,
            status="SUCCESS",
            message="Phân tích lâm sàng và suy luận thành công.",
        )
        return response, stream_gen

    def analyze_patient(
        self, request: PatientInputRequest | Mapping[str, Any]
    ) -> CDSSResponse:
        """Bí danh tương thích cho `predict_and_explain`."""
        return self.predict_and_explain(request)

    def check_system_status(self) -> dict[str, Any]:
        """Kiểm tra tình trạng sẵn sàng của các thành phần trong hệ thống."""
        # 1. Trạng thái Rule Engine
        rule_ok = len(self.rule_engine.rules) == 9

        # 2. Trạng thái RAG
        rag_count = self.knowledge_base.count()
        rag_ok = rag_count > 0

        # 3. Trạng thái Ollama
        ollama_online = self.explainer.ollama_client.is_available()
        models = self.explainer.ollama_client.list_models() if ollama_online else []

        return {
            "rule_engine": {
                "status": "ONLINE" if rule_ok else "ERROR",
                "rules_loaded": len(self.rule_engine.rules),
                "default_class": self.rule_engine.default_class,
            },
            "rag_knowledge_base": {
                "status": "ONLINE" if rag_ok else "EMPTY",
                "chunks_count": rag_count,
                "collection": self.knowledge_base.vector_store.collection_name,
            },
            "ollama_llm": {
                "status": "ONLINE" if ollama_online else "OFFLINE",
                "models_available": models,
                "target_model": self.explainer.ollama_client.model_name,
            },
            "machine_learning": {
                "status": "ONLINE" if self.ml_predictor is not None else "OFFLINE",
                "model_name": self.ml_predictor.model_name if self.ml_predictor is not None else None,
                "feature_set": self.ml_predictor.feature_set if self.ml_predictor is not None else None,
            },
            "overall_status": "READY" if (rule_ok and rag_ok) else "DEGRADED",
        }
