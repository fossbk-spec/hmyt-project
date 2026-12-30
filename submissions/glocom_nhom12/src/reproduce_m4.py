"""N12 M4 reproducibility gate: synthetic smoke or exact archived OOF only."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import importlib.metadata as md
import math
import sys

ROOT = Path(__file__).resolve().parent
EXPECTED_SHA = "e07512b8cfce8dbe45133cbcc4dbf8ad67e1c7c0ec4e08672245c66292ee3a08"
PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "threadpoolctl", "python-dateutil", "pytz", "tzdata", "six"]

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def environment():
    versions = {p: md.version(p) for p in PACKAGES}
    locked = dict(line.split("==", 1) for line in (ROOT/"requirements.txt").read_text(encoding="utf-8").splitlines() if "==" in line and not line.startswith("#"))
    if versions != locked:
        raise ValueError("Installed evaluation dependencies differ from the frozen requirements")
    return {"python": platform.python_version(), "platform": platform.system(), "device": "CPU",
            "packages": versions}

def require_close(actual, expected, name, tol=1e-10):
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol):
        raise ValueError(f"{name}: mismatch against frozen reference")

def smoke():
    # Explicitly artificial scores, not images or clinical metrics.
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score
    from evaluate_refuge import results
    y = np.array([0, 0, 1, 1])
    p = np.array([.1, .6, .4, .9])
    m = results(y, p, .5)
    if m["counts"] != {"TP":1,"FN":1,"FP":1,"TN":1}:
        raise ValueError("Synthetic confusion fixture mismatch")
    for k in ("sensitivity", "specificity", "precision", "f1", "accuracy"):
        require_close(m[k], .5, k)
    auc, ap = roc_auc_score(y,p), average_precision_score(y,p)
    require_close(auc, .75, "synthetic AUC")
    require_close(ap, 5/6, "synthetic AP")
    return {"status":"PASS", "mode":"synthetic smoke; not a model run", "n":4,
            "counts":m["counts"], "auc":auc, "ap":ap, "sensitivity":m["sensitivity"],
            "specificity":m["specificity"], "f1":m["f1"], "accuracy":m["accuracy"],
            "environment":environment()}

def replay(path):
    # Verify before reading CSV. No regeneration of the expected digest.
    if sha256(path) != EXPECTED_SHA:
        raise ValueError("OOF SHA-256 mismatch; supply the exact authorized original M4 artifact")
    from evaluate_refuge import evaluate
    result = evaluate(path)
    ref = json.loads((ROOT/"verified_metrics_summary.json").read_text(encoding="utf-8"))
    for k in ("n","positives"):
        if result[k] != ref[k]: raise ValueError(f"{k}: mismatch")
    require_close(result["threshold"],ref["threshold"],"fixed OOF threshold")
    for k in ("auc","average_precision","sensitivity","specificity","precision","f1","accuracy"):
        require_close(result["hybrid"][k],ref["hybrid"][k],k)
    if result["hybrid"]["counts"] != ref["hybrid"]["counts"]:
        raise ValueError("Pooled confusion mismatch")
    for a,b in zip(result["hybrid"]["folds"],ref["hybrid"]["folds"],strict=True):
        if a["fold"] != b["fold"] or a["counts"] != b["counts"]:
            raise ValueError("Fold confusion mismatch")
        for k in ("auc","sensitivity","specificity","precision","f1","accuracy"):
            require_close(a[k],b[k],f"fold {a['fold']} {k}")
    require_close(result["class_prior"]["auc"],ref["class_prior"]["auc"],"matched prior baseline")
    return {"status":"PASS", "mode":"archived prediction replay, not inference or training",
            "verified_input_sha256":EXPECTED_SHA, "environment":environment(),
            "n":result["n"], "positives":result["positives"], "threshold":result["threshold"],
            "hybrid":result["hybrid"], "class_prior":result["class_prior"],
            "camera_auc":result["camera_auc"],
            "patient_eye_independence":"unverified; image-level split only",
            "independent_challenge_test":"not evaluated",
            "limitations":result["limitations"]}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--oof", type=Path)
    parser.add_argument("--out", type=Path, help="New aggregate JSON; no row-level data")
    args = parser.parse_args()
    try:
        if args.out and args.out.exists(): raise FileExistsError("Choose a new output file")
        report = smoke() if args.smoke else replay(args.oof)
        payload = json.dumps(report,indent=2,allow_nan=False)+"\n"
        if args.out:
            with args.out.open("x",encoding="utf-8") as f: f.write(payload)
        print(payload,end="")
    except (OSError, ValueError, AssertionError, ImportError) as e:
        # Avoid private paths/identifiers from arbitrary exceptions in logs.
        print("FAIL: "+type(e).__name__+"; inspect authorized local input and environment.",file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
