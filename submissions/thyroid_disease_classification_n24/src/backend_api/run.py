"""Điểm khởi chạy Uvicorn cho FastAPI Backend (`127.0.0.1:8000`)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import uvicorn

from backend_api.config import APIConfig

if __name__ == "__main__":
    cfg = APIConfig()
    uvicorn.run("backend_api.main:app", host=cfg.host, port=cfg.port, reload=False)
