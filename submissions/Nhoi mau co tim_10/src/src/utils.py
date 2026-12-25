"""Shared configuration, seeding, and path utilities."""

from pathlib import Path
import random
import numpy as np
import yaml


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(config_path: Path | str | None = None) -> dict:
    root = get_project_root()
    path = Path(config_path) if config_path else root / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_project_root"] = str(root)
    return cfg


def resolve_path(cfg: dict, key: str) -> Path:
    root = Path(cfg["_project_root"])
    return root / cfg["paths"][key]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
