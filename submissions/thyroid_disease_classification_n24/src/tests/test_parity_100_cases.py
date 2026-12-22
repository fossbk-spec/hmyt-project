"""Kiểm thử đối chiếu 100 ca từ allhypo.test giữa Streamlit Backend (`backend/service.py`)
và FastAPI Backend (`backend_api/main.py`), đồng thời xác minh Rule 2 (`FTI <= 65.0`),
3 trạng thái nhất quán (`AGREEMENT`, `DISAGREEMENT`, `UNVERIFIED`), cache và SSE stream.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

from backend.schemas import PatientInputRequest
from backend.service import CDSSService
from backend_api.config import APIConfig
from backend_api.main import create_app
from machine_learning.preprocessing import read_allhypo_raw

_ALLHYPO_TEST_PATH = Path(__file__).resolve().parent.parent / "data" / "allhypo.test"


def _row_to_request_dict(row: pd.Series) -> dict[str, Any]:
    """Chuyển 1 dòng `allhypo.test` sang payload chung cho cả `PatientInputRequest` và `AnalyzeRequest`."""

    def _flt(col: str) -> float | None:
        val = row[col]
        if val in ("?", "", None) or pd.isna(val):
            return None
        return float(val)

    def _bln(col: str) -> bool:
        return str(row[col]).strip().lower() == "t"

    age_raw = _flt("age")
    age_val = int(round(age_raw)) if (age_raw is not None and 1 <= age_raw <= 120) else None
    sex_raw = row["sex"] if row["sex"] in ("M", "F") else None

    return {
        "TSH": _flt("TSH"),
        "TT4": _flt("TT4"),
        "FTI": _flt("FTI"),
        "T3": _flt("T3"),
        "T4U": _flt("T4U"),
        "age": age_val,
        "sex": sex_raw,
        "thyroid_surgery": _bln("thyroid_surgery"),
        "on_thyroxine": _bln("on_thyroxine"),
        "query_on_thyroxine": _bln("query_on_thyroxine"),
        "on_antithyroid_medication": _bln("on_antithyroid_medication"),
        "sick": _bln("sick"),
        "pregnant": _bln("pregnant"),
        "I131_treatment": _bln("I131_treatment"),
        "query_hypothyroid": _bln("query_hypothyroid"),
        "query_hyperthyroid": _bln("query_hyperthyroid"),
        "lithium": _bln("lithium"),
        "goitre": _bln("goitre"),
        "tumor": _bln("tumor"),
        "hypopituitary": _bln("hypopituitary"),
        "psych": _bln("psych"),
        "explanation_mode": "template",
    }


class TestParity100CasesAndFastAPI(unittest.TestCase):
    """Kiểm thử parity 100 ca `allhypo.test` và hợp đồng API `backend_api/`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cdss_service = CDSSService()
        cls.app = create_app(APIConfig())
        cls.client_cm = TestClient(cls.app)
        cls.client = cls.client_cm.__enter__()

        df = read_allhypo_raw(_ALLHYPO_TEST_PATH, "test")
        prim = df[df["class"] == "primary hypothyroid"]
        comp = df[df["class"] == "compensated hypothyroid"]
        neg = df[df["class"] == "negative"].head(100 - len(prim) - len(comp))
        cls.sample_100 = pd.concat([prim, comp, neg], ignore_index=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)

    def test_parity_100_allhypo_test_cases(self) -> None:
        """100 ca phân tầng từ `allhypo.test` khớp tuyệt đối Rule, ML class và sai số xác suất < 1e-6."""
        self.assertEqual(len(self.sample_100), 100)
        max_prob_diff = 0.0
        seen_statuses: set[str] = set()

        for idx, row in self.sample_100.iterrows():
            req_dict = _row_to_request_dict(row)
            old_res = self.cdss_service.predict_and_explain(PatientInputRequest(**req_dict))

            resp = self.client.post("/api/v1/analyze", json=req_dict)
            self.assertEqual(resp.status_code, 200, f"Dòng {idx} lỗi HTTP: {resp.text}")
            new_res = resp.json()

            self.assertEqual(
                new_res["rule_based"]["predicted_class"],
                old_res.predicted_class,
                f"Khác lớp Rule tại dòng {idx}",
            )
            self.assertEqual(
                new_res["rule_based"]["triggered_rule_ids"],
                list(old_res.triggered_rule_ids),
                f"Khác rule_ids tại dòng {idx}",
            )
            self.assertEqual(
                new_res["rule_based"]["is_default"],
                old_res.is_default,
                f"Khác is_default tại dòng {idx}",
            )
            self.assertEqual(
                new_res["rule_based"]["clinical_alert"],
                old_res.clinical_alert,
                f"Khác clinical_alert tại dòng {idx}",
            )
            self.assertEqual(
                new_res["machine_learning"]["predicted_class"],
                old_res.ml_predicted_class,
                f"Khác lớp ML tại dòng {idx}",
            )

            new_probs = new_res["machine_learning"]["probabilities"]
            for cls_name, old_prob in old_res.ml_probabilities.items():
                diff = abs(float(old_prob) - float(new_probs[cls_name]))
                max_prob_diff = max(max_prob_diff, diff)
                self.assertLess(
                    diff,
                    1e-6,
                    f"Sai số xác suất {cls_name} >= 1e-6 tại dòng {idx}: {diff}",
                )

            seen_statuses.add(new_res["consistency"]["status"])

        self.assertLess(max_prob_diff, 1e-6)
        self.assertIn("AGREEMENT", seen_statuses)

    def test_rule_2_boundary_fti_le_65(self) -> None:
        """Xác minh Rule 2 sử dụng chính xác điều kiện `TSH > 6.0 AND FTI <= 65.0`."""
        base = {
            "TSH": 10.0,
            "TT4": 100.0,
            "T3": 1.5,
            "T4U": 1.0,
            "age": 45,
            "sex": "F",
            "thyroid_surgery": False,
            "on_thyroxine": False,
            "explanation_mode": "template",
        }

        # Biên dưới / bằng: FTI = 65.0 -> PHẢI kích hoạt Rule 2 (primary)
        r_eq = self.client.post("/api/v1/analyze", json={**base, "FTI": 65.0}).json()
        self.assertIn(2, r_eq["rule_based"]["triggered_rule_ids"])
        self.assertEqual(r_eq["rule_based"]["predicted_class"], "primary")
        rule_2_details = [r for r in r_eq["rule_based"]["triggered_rules"] if r["rule_id"] == 2]
        self.assertEqual(len(rule_2_details), 1)
        self.assertIn("FTI <= 65.0", rule_2_details[0]["condition_summary"])

        # Vượt ngưỡng: FTI = 65.1 -> KHÔNG kích hoạt Rule 2 (chuyển sang Rule 3: compensated)
        r_gt = self.client.post("/api/v1/analyze", json={**base, "FTI": 65.1}).json()
        self.assertNotIn(2, r_gt["rule_based"]["triggered_rule_ids"])
        self.assertEqual(r_gt["rule_based"]["predicted_class"], "compensated")

    def test_three_consistency_states(self) -> None:
        """Kiểm tra đủ 3 trạng thái `AGREEMENT`, `DISAGREEMENT`, `UNVERIFIED`."""
        # 1. AGREEMENT (primary điển hình)
        agree_payload = {
            "TSH": 85.0,
            "TT4": 25.0,
            "FTI": 26.3,
            "T3": 0.7,
            "T4U": 0.95,
            "age": 60,
            "sex": "F",
            "explanation_mode": "template",
        }
        r_agree = self.client.post("/api/v1/analyze", json=agree_payload).json()
        self.assertEqual(r_agree["consistency"]["status"], "AGREEMENT")
        self.assertTrue(r_agree["consistency"]["is_agreement"])

        # 2. DISAGREEMENT (ca thực tế dòng 33 của allhypo.test: Rule=primary vs ML=compensated)
        df = read_allhypo_raw(_ALLHYPO_TEST_PATH, "test")
        disagree_payload = _row_to_request_dict(df.iloc[33])
        r_dis = self.client.post("/api/v1/analyze", json=disagree_payload).json()
        self.assertEqual(r_dis["consistency"]["status"], "DISAGREEMENT")
        self.assertFalse(r_dis["consistency"]["is_agreement"])

        # 3a. UNVERIFIED khi Rule Engine rơi vào default fallback do thiếu chỉ số
        unv_missing = {
            "TSH": 25.0,
            "TT4": None,
            "FTI": None,
            "T3": 1.8,
            "T4U": None,
            "age": 50,
            "sex": "F",
            "explanation_mode": "template",
        }
        r_unv = self.client.post("/api/v1/analyze", json=unv_missing).json()
        self.assertTrue(r_unv["rule_based"]["is_default"])
        self.assertEqual(r_unv["consistency"]["status"], "UNVERIFIED")
        self.assertIsNone(r_unv["consistency"]["is_agreement"])

        # 3b. UNVERIFIED khi ML predictor không sẵn sàng
        rt = self.app.state.runtime
        saved_ml = rt.ml_predictor
        try:
            rt.ml_predictor = None
            rt.cache.clear()
            r_no_ml = self.client.post("/api/v1/analyze", json=agree_payload).json()
            self.assertFalse(r_no_ml["machine_learning"]["available"])
            self.assertEqual(r_no_ml["consistency"]["status"], "UNVERIFIED")
        finally:
            rt.ml_predictor = saved_ml
            rt.cache.clear()

    def test_health_cache_and_sse_stream_contract(self) -> None:
        """Kiểm tra `/api/v1/health`, CORS Private Network, LRU Cache và SSE `/api/v1/explain/stream`."""
        h = self.client.get("/api/v1/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.headers.get("Access-Control-Allow-Private-Network"), "true")
        h_data = h.json()
        self.assertEqual(h_data["status"], "OK")
        self.assertEqual(h_data["rule_engine"]["rules_loaded"], 9)
        self.assertGreater(h_data["rag"]["chunks_indexed"], 0)

        payload = {
            "analysis_id": "req-cache-1",
            "TSH": 8.5,
            "TT4": 95.0,
            "FTI": 95.0,
            "T3": 1.8,
            "T4U": 1.0,
            "age": 45,
            "sex": "F",
            "explanation_mode": "template",
        }
        r1 = self.client.post("/api/v1/analyze", json=payload).json()
        self.assertFalse(r1["cache_hit"])

        r2 = self.client.post("/api/v1/analyze", json={**payload, "analysis_id": "req-cache-2"}).json()
        self.assertTrue(r2["cache_hit"])
        self.assertEqual(r2["analysis_id"], "req-cache-2")
        self.assertEqual(r2["rule_based"]["predicted_class"], r1["rule_based"]["predicted_class"])

        with self.client.stream("POST", "/api/v1/explain/stream", json=payload) as s_resp:
            self.assertEqual(s_resp.status_code, 200)
            events: list[dict[str, Any]] = []
            for line in s_resp.iter_lines():
                if line.startswith("data:"):
                    events.append(json.loads(line[5:].strip()))

        evt_names = [e["event"] for e in events]
        self.assertEqual(evt_names[0], "meta")
        self.assertIn("chunk", evt_names)
        self.assertEqual(evt_names[-1], "done")
        self.assertIn("citations", events[0]["data"])
        done_data = events[-1]["data"]
        self.assertTrue(done_data["is_valid_validation"])
        self.assertTrue(len(done_data["full_text"].strip()) > 0)


if __name__ == "__main__":
    unittest.main()
