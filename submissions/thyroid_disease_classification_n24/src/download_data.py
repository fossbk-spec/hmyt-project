"""Tải và kiểm chứng toàn vẹn bộ dữ liệu công khai UCI Thyroid Disease (allhypo).

Sử dụng hoàn toàn thư viện chuẩn Python để tải từ UCI Machine Learning Repository,
trích xuất 3 tệp `allhypo.data`, `allhypo.test`, `allhypo.names` vào `src/data/`
và đối chiếu SHA-256 trước khi huấn luyện lại mô hình.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

UCI_THYROID_ZIP_URL = "https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip"

EXPECTED_SHA256: dict[str, str] = {
    "allhypo.data": "273bfa43c6ad226204cb42d17365143723786db447b074abb71a23a632c1ff53",
    "allhypo.test": "4dc8a3964d76944ad84e7c242c7155684a3d603576245f2ed64e2c6d072d9422",
    "allhypo.names": "b06f841e7bc9d5e48ec7300c5772ef91d46af08457212bc95627d5564e067089",
}


def sha256_bytes(content: bytes) -> str:
    """Tính mã băm SHA-256 dạng thập lục phân chữ thường."""
    return hashlib.sha256(content).hexdigest()


def download_and_extract(
    output_dir: Path,
    url: str = UCI_THYROID_ZIP_URL,
    force: bool = False,
) -> dict[str, str]:
    """Tải archive UCI Allhypo, giải nén 3 tệp mục tiêu và xác minh SHA-256."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not force and all((output_dir / name).exists() for name in EXPECTED_SHA256):
        verified = {}
        all_ok = True
        for name, expected in EXPECTED_SHA256.items():
            actual = sha256_bytes((output_dir / name).read_bytes())
            if actual != expected:
                all_ok = False
                break
            verified[name] = actual
        if all_ok:
            print(f"[OK] Đã có đủ 3 tệp tại {output_dir} và khớp SHA-256.")
            return verified

    print(f"[INFO] Đang tải dữ liệu từ {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Thyroid-CDSS-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        zip_bytes = resp.read()

    results: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        members = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
        for target_name, expected_hash in EXPECTED_SHA256.items():
            if target_name not in members:
                raise FileNotFoundError(
                    f"Không tìm thấy '{target_name}' trong gói tải về từ UCI."
                )
            data = zf.read(members[target_name])
            actual_hash = sha256_bytes(data)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 không khớp cho {target_name}: "
                    f"nhận được {actual_hash}, kỳ vọng {expected_hash}"
                )
            dest = output_dir / target_name
            dest.write_bytes(data)
            results[target_name] = actual_hash
            print(f"[PASS] {target_name} ({len(data):,} bytes) | SHA-256: {actual_hash}")

    return results


def main() -> None:
    default_dir = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(
        description="Tải bộ dữ liệu UCI Allhypo và kiểm chứng SHA-256."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_dir,
        help="Thư mục đích lưu allhypo.data, allhypo.test, allhypo.names.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Tải lại kể cả khi tệp đã tồn tại và khớp SHA-256.",
    )
    args = parser.parse_args()
    download_and_extract(output_dir=args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
