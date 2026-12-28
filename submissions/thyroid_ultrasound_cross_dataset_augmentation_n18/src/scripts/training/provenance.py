"""Small helpers for recording reproducible training-run provenance."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_files(paths: Iterable[Path]) -> Dict[str, str]:
    return {path.as_posix(): sha256_file(path) for path in paths}


def training_code_paths(workspace: Path) -> tuple[Path, ...]:
    scripts = workspace / "scripts"
    return (
        scripts / "training" / "train.py",
        scripts / "training" / "run_preprocessing_screening.py",
        scripts / "training" / "experiment_config.py",
        scripts / "training" / "provenance.py",
        scripts / "data_loading" / "dataset.py",
        scripts / "modeling" / "model.py",
        scripts / "modeling" / "metrics.py",
        scripts / "preprocessing" / "preprocess.py",
        scripts / "preprocessing" / "fit_nyul_landmarks.py",
    )


def git_revision(workspace: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=str(workspace),
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def build_provenance(
    configuration: Dict[str, Any],
    workspace: Path,
    manifest_path: Path,
    code_paths: Iterable[Path],
    input_paths: Optional[Iterable[Path]] = None,
) -> Dict[str, Any]:
    manifest_hash = sha256_file(manifest_path)
    input_hashes = {
        path.as_posix(): sha256_file(path) for path in (input_paths or ())
    }
    code_hashes = sha256_files(code_paths)
    revision = git_revision(workspace)
    fingerprint = {
        "arguments": configuration,
        "thyroidxl_manifest_sha256": manifest_hash,
        "input_sha256": input_hashes,
        "code_sha256": code_hashes,
        "git_revision": revision,
    }
    return {
        "config_hash": sha256_json(fingerprint),
        "manifest_hash": manifest_hash,
        "input_sha256": input_hashes,
        "code_sha256": code_hashes,
        "code_revision": revision,
    }
