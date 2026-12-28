"""Script nạp kho tri thức chính thức (`rag/chroma_db/`) và đánh giá RAG-1 (Q1–Q6) & RAG-2 (Hybrid Benchmark 12 truy vấn).

Xuất 2 file báo cáo JSON:
1. `rag/documents/verification_reports/rag_q1_q6_eval_results.json`
2. `rag/documents/verification_reports/rag2_hybrid_eval_results.json`
"""

from __future__ import annotations

import json
from typing import Any

from rag.config import RAGConfig
from rag.knowledge_base import KnowledgeBase
from rag.retriever import EvidenceChunk, SearchMode

EVAL_SCENARIOS: list[dict[str, Any]] = [
    {
        "scenario_id": "Q1",
        "description": "Giải thích rule prediction (primary)",
        "query": "Why are TSH > 6.0 and FTI <= 65.0 classified as primary hypothyroid?",
        "rule_ids": [1, 2],
        "predicted_class": "primary",
        "category": None,
        "top_k": 5,
        "expected_sources": ["primary_hypothyroidism.md", "fti_calculation_and_meaning.md"],
    },
    {
        "scenario_id": "Q2",
        "description": "Giải thích disagreement ML vs Rule (compensated)",
        "query": "How to interpret disagreement between compensated hypothyroidism and negative classification near TSH and FTI thresholds?",
        "rule_ids": [3, 4],
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": [
            "compensated_hypothyroidism.md",
            "tsh_interpretation.md",
            "fti_calculation_and_meaning.md",
        ],
    },
    {
        "scenario_id": "Q3",
        "description": "Tra cứu giá trị tham chiếu xét nghiệm",
        "query": "What are the normal reference ranges and SI unit conversions for TSH, TT4, T3, T4U, and FTI?",
        "rule_ids": None,
        "predicted_class": None,
        "category": "clinical_guideline",
        "top_k": 5,
        "expected_sources": ["thyroid_lab_reference_ranges.md"],
    },
    {
        "scenario_id": "Q4",
        "description": "Tra cứu bệnh lý tuyến giáp (compensated)",
        "query": "Definition, pathophysiology, and diagnostic criteria of compensated subclinical hypothyroidism",
        "rule_ids": None,
        "predicted_class": "compensated",
        "category": None,
        "top_k": 5,
        "expected_sources": ["compensated_hypothyroidism.md"],
    },
    {
        "scenario_id": "Q5",
        "description": "Giải thích cảnh báo lâm sàng secondary",
        "query": "What is SUSPECT_SECONDARY_HYPOTHYROID and how does secondary hypothyroidism differ from primary?",
        "rule_ids": None,
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": ["secondary_hypothyroidism.md"],
    },
    {
        "scenario_id": "Q6",
        "description": "Giải thích thuật toán C5.0",
        "query": "How does C5.0 unordered ruleset weighted voting, Laplace confidence, and default class fallback work?",
        "rule_ids": None,
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": ["c5_algorithm_explanation.md"],
    },
]

EXACT_KEYWORD_BENCHMARK: list[dict[str, Any]] = [
    {
        "scenario_id": "K1",
        "description": "Ngưỡng số FTI <= 65.0",
        "query": "FTI <= 65.0",
        "rule_ids": None,
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": [
            "fti_calculation_and_meaning.md",
            "primary_hypothyroidism.md",
            "c5_original_rules.json",
        ],
    },
    {
        "scenario_id": "K2",
        "description": "Rule 4 ngưỡng T3 <= 2.3",
        "query": "Rule 4 T3 <= 2.3",
        "rule_ids": None,
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": ["compensated_hypothyroidism.md", "c5_original_rules.json"],
    },
    {
        "scenario_id": "K3",
        "description": "Tra cứu DOI ATA 2014 chính xác",
        "query": "10.1089/thy.2014.0028",
        "rule_ids": None,
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": [
            "primary_hypothyroidism.md",
            "tsh_interpretation.md",
            "thyroid_lab_reference_ranges.md",
            "secondary_hypothyroidism.md",
        ],
    },
    {
        "scenario_id": "K4",
        "description": "T4U pregnant median trong Allhypo",
        "query": "T4U pregnant median",
        "rule_ids": None,
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": ["fti_calculation_and_meaning.md", "thyroid_lab_reference_ranges.md"],
    },
    {
        "scenario_id": "K5",
        "description": "Cơ chế default fallback",
        "query": "default fallback",
        "rule_ids": None,
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": ["c5_algorithm_explanation.md", "README.md"],
    },
    {
        "scenario_id": "K6",
        "description": "Mã cờ cảnh báo SUSPECT_SECONDARY_HYPOTHYROID",
        "query": "SUSPECT_SECONDARY_HYPOTHYROID",
        "rule_ids": None,
        "predicted_class": None,
        "category": None,
        "top_k": 5,
        "expected_sources": ["secondary_hypothyroidism.md", "README.md", "decision_brief.md"],
    },
]


def _format_hits(hits: list[EvidenceChunk]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for chunk in hits:
        snippet = chunk.content[:240].replace("\n", " ").strip()
        if len(chunk.content) > 240:
            snippet += "..."
        formatted.append(
            {
                "chunk_id": chunk.chunk_id,
                "score": chunk.score,
                "source_document": chunk.metadata.get("source_document"),
                "section": chunk.metadata.get("section"),
                "category": chunk.metadata.get("category"),
                "related_rule_ids": chunk.metadata.get("related_rule_ids", []),
                "citations": chunk.citations,
                "snippet": snippet,
            }
        )
    return formatted


def _compute_ir_metrics(hits: list[EvidenceChunk], expected_sources: list[str]) -> dict[str, float]:
    retrieved_docs = [str(h.metadata.get("source_document", "")) for h in hits]
    expected_set = set(expected_sources)

    hit_at_5 = 1.0 if any(doc in expected_set for doc in retrieved_docs) else 0.0
    matched_unique = {doc for doc in retrieved_docs if doc in expected_set}
    recall_at_5 = len(matched_unique) / len(expected_set) if expected_set else 0.0

    mrr = 0.0
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in expected_set:
            mrr = 1.0 / rank
            break

    return {
        "hit_at_5": round(hit_at_5, 6),
        "recall_at_5": round(recall_at_5, 6),
        "mrr": round(mrr, 6),
    }


def run_rag_evaluation(config: RAGConfig | None = None) -> dict[str, Any]:
    """Nạp idempotent project_docs + fact_sheets và chạy đánh giá Q1–Q6 + Hybrid Benchmark."""
    cfg = config or RAGConfig()
    kb = KnowledgeBase(config=cfg)

    kb.reset()
    project_chunks = kb.ingest_project_docs(prepare_if_missing=True)
    fact_sheet_chunks = kb.ingest_directory(
        cfg.fact_sheets_dir,
        source_type="fact_sheet",
        allow_unapproved_fact_sheets=True,
    )
    total_chunks = kb.count()

    # 1. Đánh giá Q1–Q6 (mặc định hybrid + auto_route)
    q1_q6_results: list[dict[str, Any]] = []
    for sc in EVAL_SCENARIOS:
        hits = kb.retrieve_evidence(
            query=sc["query"],
            rule_ids=sc["rule_ids"],
            predicted_class=sc["predicted_class"],
            category=sc["category"],
            top_k=sc["top_k"],
        )
        formatted_hits = _format_hits(hits)
        q1_q6_results.append(
            {
                "scenario_id": sc["scenario_id"],
                "description": sc["description"],
                "query": sc["query"],
                "filters": {
                    "rule_ids": sc["rule_ids"],
                    "predicted_class": sc["predicted_class"],
                    "category": sc["category"],
                    "top_k": sc["top_k"],
                },
                "num_results": len(formatted_hits),
                "results": formatted_hits,
            }
        )

    q1_q6_output = {
        "collection_name": cfg.collection_name,
        "embedding_model": cfg.embedding_model,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "ingestion_summary": {
            "project_docs_chunks": project_chunks,
            "fact_sheets_chunks": fact_sheet_chunks,
            "total_chunks_in_store": total_chunks,
        },
        "scenarios": q1_q6_results,
    }

    report_dir = cfg.verification_reports_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "rag_q1_q6_eval_results.json").write_text(
        json.dumps(q1_q6_output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 2. Benchmark đối chứng 12 truy vấn: Semantic vs BM25 vs Hybrid (RRF)
    all_12_queries = EVAL_SCENARIOS + EXACT_KEYWORD_BENCHMARK
    modes: tuple[SearchMode, ...] = ("semantic", "bm25", "hybrid")
    mode_summaries: dict[str, dict[str, Any]] = {}
    per_query_comparison: list[dict[str, Any]] = []

    for sc in all_12_queries:
        query_entry: dict[str, Any] = {
            "scenario_id": sc["scenario_id"],
            "description": sc["description"],
            "query": sc["query"],
            "expected_sources": sc["expected_sources"],
            "modes": {},
        }
        for mode in modes:
            hits = kb.retrieve_evidence(
                query=sc["query"],
                rule_ids=sc["rule_ids"],
                predicted_class=sc["predicted_class"],
                category=sc["category"],
                top_k=sc["top_k"],
                search_mode=mode,
                auto_route=True,
            )
            metrics = _compute_ir_metrics(hits, sc["expected_sources"])
            query_entry["modes"][mode] = {
                "metrics": metrics,
                "top_sources": [str(h.metadata.get("source_document")) for h in hits],
                "top1_score": hits[0].score if hits else 0.0,
            }
        per_query_comparison.append(query_entry)

    for mode in modes:
        n = len(per_query_comparison)
        avg_hit = sum(q["modes"][mode]["metrics"]["hit_at_5"] for q in per_query_comparison) / n
        avg_recall = sum(q["modes"][mode]["metrics"]["recall_at_5"] for q in per_query_comparison) / n
        avg_mrr = sum(q["modes"][mode]["metrics"]["mrr"] for q in per_query_comparison) / n
        mode_summaries[mode] = {
            "num_queries": n,
            "hit_at_5": round(avg_hit, 6),
            "recall_at_5": round(avg_recall, 6),
            "mrr": round(avg_mrr, 6),
        }

    hybrid_output = {
        "benchmark_name": "RAG-2 Semantic vs BM25 vs Hybrid (RRF) 12-Query Benchmark",
        "ingestion_summary": q1_q6_output["ingestion_summary"],
        "mode_summaries": mode_summaries,
        "queries": per_query_comparison,
    }
    (report_dir / "rag2_hybrid_eval_results.json").write_text(
        json.dumps(hybrid_output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {"q1_q6": q1_q6_output, "hybrid_benchmark": hybrid_output}


if __name__ == "__main__":
    res = run_rag_evaluation()
    print("Ingestion:", json.dumps(res["q1_q6"]["ingestion_summary"], ensure_ascii=False))
    print("RAG-2 Benchmark:", json.dumps(res["hybrid_benchmark"]["mode_summaries"], indent=2, ensure_ascii=False))
