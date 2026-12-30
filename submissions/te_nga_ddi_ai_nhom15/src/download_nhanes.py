#!/usr/bin/env python3
"""Download and verify the three NHANES 2001-2002 files used by this project.

Standard library only, so it runs before `pip install -r requirements.txt`.

    python download_nhanes.py              # into ./nhanes next to this script
    python download_nhanes.py --dest DIR   # somewhere else
    python download_nhanes.py --force      # re-download even if present
    python download_nhanes.py --check      # verify only, download nothing
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

# SHA-256 of the files this project's published results were computed from.
# Recorded 2026-12-27. See README and Appendix A1.
EXPECTED = {
    "DEMO_B.xpt":   "6458dc2307cee244ab6ba26f70ec78c7b842ffc68e668bc43f0ab6b9737937d9",
    "BAQ_B.xpt":    "1b2df48cc8d48074ba9a29cc15323ed8981843be78d0f34db4095cf40e8d4d84",
    "RXQ_RX_B.xpt": "221450bde49dbcf22383b7d9df04bf9beddb62e4e363fb4ff7c63e484129ef40",
}

# CDC has changed its URL layout more than once, and the extension case varies
# by cycle. Try each pattern in order; the checksum decides whether we got the
# right bytes, so a wrong guess costs one failed request, not a wrong dataset.
URL_PATTERNS = [
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/{stem}.xpt",
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/{stem}.XPT",
    "https://wwwn.cdc.gov/Nchs/Nhanes/2001-2002/{stem}.XPT",
    "https://wwwn.cdc.gov/Nchs/Nhanes/2001-2002/{stem}.xpt",
]

UA = "Mozilla/5.0 (compatible; NHANES-fetch/1.0; academic use)"
TIMEOUT = 60


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def human(n: int) -> str:
    return f"{n / 1e6:.2f} MB"


def fetch(url: str, target: Path) -> tuple[bool, str]:
    """Download url to target atomically. Returns (ok, message)."""
    tmp = target.with_suffix(target.suffix + ".part")
    # \r progress only makes sense on a terminal; piped to a log it is noise.
    show_progress = sys.stdout.isatty()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            while True:
                block = resp.read(1 << 16)
                if not block:
                    break
                out.write(block)
                got += len(block)
                if show_progress:
                    if total:
                        pct = 100 * got / total
                        print(f"\r      {human(got)} / {human(total)}  ({pct:5.1f}%)",
                              end="", flush=True)
                    else:
                        print(f"\r      {human(got)}", end="", flush=True)
        if show_progress:
            print()
        if got == 0:
            tmp.unlink(missing_ok=True)
            return False, "empty response"
        tmp.replace(target)
        return True, f"{human(got)}"
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        return False, f"HTTP {e.code}"
    except urllib.error.URLError as e:
        tmp.unlink(missing_ok=True)
        return False, f"unreachable ({e.reason})"
    except Exception as e:                                  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        return False, f"{type(e).__name__}: {e}"


def handle(name: str, want: str, dest: Path, force: bool, check_only: bool) -> str:
    """Return one of: ok, repaired, downloaded, mismatch, missing, failed."""
    target = dest / name
    stem = name.rsplit(".", 1)[0]

    if target.exists() and not force:
        got = sha256(target)
        if got == want:
            print(f"  [ok]      {name:14s} already present, checksum matches")
            return "ok"
        print(f"  [BAD]     {name:14s} present but checksum does NOT match")
        print(f"            expected {want}")
        print(f"            found    {got}")
        if check_only:
            return "mismatch"
        print("            re-downloading")

    if check_only:
        print(f"  [missing] {name:14s} not present")
        return "missing"

    for url in URL_PATTERNS:
        full = url.format(stem=stem)
        print(f"  [get]     {name:14s} {full}")
        ok, msg = fetch(full, target)
        if not ok:
            print(f"            {msg} - trying next pattern")
            continue
        got = sha256(target)
        if got == want:
            print(f"  [ok]      {name:14s} downloaded {msg}, checksum matches")
            return "downloaded"
        print(f"  [BAD]     {name:14s} downloaded but checksum does NOT match")
        print(f"            expected {want}")
        print(f"            found    {got}")
        print("            CDC may have re-released this file. The pipeline will")
        print("            still run, but published figures may not reproduce.")
        return "mismatch"

    print(f"  [FAIL]    {name:14s} every URL pattern failed")
    return "failed"


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=here / "nhanes",
                    help="target folder (default: ./nhanes next to this script)")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--check", action="store_true", help="verify only, download nothing")
    args = ap.parse_args()

    dest: Path = args.dest
    if not args.check:
        dest.mkdir(parents=True, exist_ok=True)
    elif not dest.is_dir():
        print(f"No such folder: {dest}")
        return 2

    print(f"NHANES 2001-2002 - 3 files -> {dest}\n")
    results = {n: handle(n, h, dest, args.force, args.check) for n, h in EXPECTED.items()}

    print()
    good = sum(1 for r in results.values() if r in ("ok", "downloaded"))
    print(f"{good}/{len(EXPECTED)} files present and verified.")

    if good == len(EXPECTED):
        print("Ready. Next: python nhanes_pipeline.py")
        return 0

    for name, r in results.items():
        if r == "failed":
            print(f"  {name}: could not be downloaded. Check your connection, or")
            print("    download it by hand from https://wwwn.cdc.gov/nchs/nhanes/")
            print("    (Continuous NHANES -> 2001-2002), then re-run with --check.")
        elif r == "mismatch":
            print(f"  {name}: checksum mismatch - see the message above.")
        elif r == "missing":
            print(f"  {name}: not present (run without --check to download).")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
