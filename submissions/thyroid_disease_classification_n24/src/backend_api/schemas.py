"""Lược đồ Pydantic v2 cho FastAPI Backend (`backend_api/`)."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """Yêu cầu phân tích ca bệnh gửi từ Frontend v2 hoặc client API."""

    analysis_id: Optional[str] = Field(None, description="ID phiên phân tích do client sinh (tùy chọn)")

    # Chỉ số xét nghiệm huyết thanh
    TSH: Optional[float] = Field(None, description="Hormone kích thích tuyến giáp (mU/L)")
    TT4: Optional[float] = Field(None, description="Thyroxine toàn phần (nmol/L)")
    FTI: Optional[float] = Field(None, description="Chỉ số Thyroxine tự do")
    T3: Optional[float] = Field(None, description="Triiodothyronine toàn phần (nmol/L)")
    T4U: Optional[float] = Field(None, description="Hệ số hấp thu T4")

    # Nhân khẩu học
    age: Optional[int] = Field(None, ge=0, le=120, description="Tuổi bệnh nhân")
    sex: Optional[str] = Field("F", description="Giới tính ('M' hoặc 'F')")

    # Tiền sử & lâm sàng
    thyroid_surgery: bool = False
    on_thyroxine: bool = False
    query_on_thyroxine: bool = False
    on_antithyroid_medication: bool = False
    sick: bool = False
    pregnant: bool = False
    I131_treatment: bool = False
    query_hypothyroid: bool = False
    query_hyperthyroid: bool = False
    lithium: bool = False
    goitre: bool = False
    tumor: bool = False
    hypopituitary: bool = False
    psych: bool = False

    # Tùy chọn diễn giải
    explanation_mode: Literal["auto", "template", "ollama", "cloud", "groq", "gemini", "mock"] = "auto"
    provider: Optional[Literal["groq", "gemini", "template", "mock"]] = None
    user_question: Optional[str] = None

    def to_features_dict(self) -> dict[str, Any]:
        """Chuyển đổi sang từ điển đặc trưng chuẩn hóa dùng chung cho RuleEngine & ML."""
        features: dict[str, Any] = {
            "TSH": self.TSH,
            "TT4": self.TT4,
            "FTI": self.FTI,
            "T3": self.T3,
            "T4U": self.T4U,
            "age": self.age,
            "sex": self.sex,
            "thyroid surgery": "t" if self.thyroid_surgery else "f",
            "thyroid_surgery": "t" if self.thyroid_surgery else "f",
            "on thyroxine": "t" if self.on_thyroxine else "f",
            "on_thyroxine": "t" if self.on_thyroxine else "f",
            "query_on_thyroxine": "t" if self.query_on_thyroxine else "f",
            "on_antithyroid_medication": "t" if self.on_antithyroid_medication else "f",
            "sick": "t" if self.sick else "f",
            "pregnant": "t" if self.pregnant else "f",
            "I131_treatment": "t" if self.I131_treatment else "f",
            "query_hypothyroid": "t" if self.query_hypothyroid else "f",
            "query_hyperthyroid": "t" if self.query_hyperthyroid else "f",
            "lithium": "t" if self.lithium else "f",
            "goitre": "t" if self.goitre else "f",
            "tumor": "t" if self.tumor else "f",
            "hypopituitary": "t" if self.hypopituitary else "f",
            "psych": "t" if self.psych else "f",
        }
        if features["FTI"] is None and features["TT4"] is not None and features["T4U"] is not None:
            try:
                t4u_val = float(features["T4U"])
                if t4u_val > 0:
                    features["FTI"] = round(float(features["TT4"]) / t4u_val, 2)
            except (TypeError, ValueError):
                pass
        return features


class TriggeredRuleDetail(BaseModel):
    rule_id: int
    target_class: str
    confidence: float
    condition_summary: str


class RuleResultSchema(BaseModel):
    predicted_class: str
    class_display_name: str
    is_default: bool
    triggered_rule_ids: list[int]
    triggered_rules: list[TriggeredRuleDetail]
    class_scores: dict[str, float]
    has_conflict: bool
    clinical_alert: Optional[str] = None
    evidence_status: str


class MLResultSchema(BaseModel):
    predicted_class: Optional[str] = None
    predicted_class_full: Optional[str] = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    top_features: list[dict[str, Any]] = Field(default_factory=list)
    model_name: str
    feature_set: str
    available: bool
    xai_method: Optional[str] = "TreeSHAP"
    explained_class: Optional[str] = None
    expected_value: Optional[float] = None
    decision_value: Optional[float] = None
    additivity_residual: Optional[float] = None
    is_additive: Optional[bool] = None
    xai_status: Optional[str] = "AVAILABLE"


class ConsistencySchema(BaseModel):
    status: Literal["AGREEMENT", "DISAGREEMENT", "UNVERIFIED"]
    is_agreement: Optional[bool] = None
    reason: str


class CitationSchema(BaseModel):
    title: str
    text: str
    doi_or_url: Optional[str] = None
    section: Optional[str] = None


class RAGEvidenceSchema(BaseModel):
    chunk_id: str
    score: float
    source_document: str
    section: str
    content: str
    citations: list[str]


class AnalyzeResponse(BaseModel):
    """Phản hồi chuẩn hóa từ endpoint `POST /api/v1/analyze`."""

    analysis_id: str
    cache_hit: bool = False
    latency_ms: float
    features_snapshot: dict[str, Any]
    rule_based: RuleResultSchema
    machine_learning: MLResultSchema
    consistency: ConsistencySchema
    generation_mode: str
    explanation_markdown: str
    structured_sections: dict[str, str]
    citations: list[CitationSchema]
    rag_evidences: list[RAGEvidenceSchema] = Field(default_factory=list)
    is_valid_validation: bool
    validation_details: dict[str, Any]
    final_clinical_assessment: str = ""
    safety_override: bool = False
    out_of_scope_note: Optional[str] = None


class StreamEvent(BaseModel):
    """Sự kiện SSE cho endpoint `POST /api/v1/explain/stream`."""

    event: Literal["meta", "chunk", "done", "error"]
    analysis_id: str
    data: dict[str, Any]


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatStreamRequest(BaseModel):
    """Yêu cầu trò chuyện tiếp nối cho endpoint `POST /api/v1/chat/stream`."""

    analysis_id: Optional[str] = Field(None, description="ID phiên phân tích")
    user_question: str = Field(..., description="Câu hỏi tiếp nối của người dùng")
    chat_history: list[ChatHistoryItem] = Field(default_factory=list, description="Lịch sử trao đổi gần nhất")
    explanation_mode: Literal["auto", "template", "ollama", "cloud", "groq", "gemini", "mock"] = "cloud"
    provider: Optional[Literal["groq", "gemini", "template", "mock"]] = None

    # Chỉ số xét nghiệm huyết thanh
    TSH: Optional[float] = None
    TT4: Optional[float] = None
    FTI: Optional[float] = None
    T3: Optional[float] = None
    T4U: Optional[float] = None

    # Nhân khẩu học
    age: Optional[int] = None
    sex: Optional[str] = "F"

    # Tiền sử & lâm sàng
    thyroid_surgery: bool = False
    on_thyroxine: bool = False
    query_on_thyroxine: bool = False
    on_antithyroid_medication: bool = False
    sick: bool = False
    pregnant: bool = False
    I131_treatment: bool = False
    query_hypothyroid: bool = False
    query_hyperthyroid: bool = False
    lithium: bool = False
    goitre: bool = False
    tumor: bool = False
    hypopituitary: bool = False
    psych: bool = False

    def to_features_dict(self) -> dict[str, Any]:
        """Chuyển đổi sang từ điển đặc trưng chuẩn hóa dùng cho RAG query & Context."""
        features: dict[str, Any] = {
            "TSH": self.TSH,
            "TT4": self.TT4,
            "FTI": self.FTI,
            "T3": self.T3,
            "T4U": self.T4U,
            "age": self.age,
            "sex": self.sex,
            "thyroid surgery": "t" if self.thyroid_surgery else "f",
            "thyroid_surgery": "t" if self.thyroid_surgery else "f",
            "on thyroxine": "t" if self.on_thyroxine else "f",
            "on_thyroxine": "t" if self.on_thyroxine else "f",
            "query_on_thyroxine": "t" if self.query_on_thyroxine else "f",
            "on_antithyroid_medication": "t" if self.on_antithyroid_medication else "f",
            "sick": "t" if self.sick else "f",
            "pregnant": "t" if self.pregnant else "f",
            "I131_treatment": "t" if self.I131_treatment else "f",
            "query_hypothyroid": "t" if self.query_hypothyroid else "f",
            "query_hyperthyroid": "t" if self.query_hyperthyroid else "f",
            "lithium": "t" if self.lithium else "f",
            "goitre": "t" if self.goitre else "f",
            "tumor": "t" if self.tumor else "f",
            "hypopituitary": "t" if self.hypopituitary else "f",
            "psych": "t" if self.psych else "f",
        }
        if features["FTI"] is None and features["TT4"] is not None and features["T4U"] is not None:
            try:
                t4u_val = float(features["T4U"])
                if t4u_val > 0:
                    features["FTI"] = round(float(features["TT4"]) / t4u_val, 2)
            except (TypeError, ValueError):
                pass
        return features
