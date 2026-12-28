# NHẬT KÝ TÁI LẬP THỰC NGHIỆM (REPRODUCIBILITY LOG)

**Dự án:** Thyroid-CDSS  
**Module:** `rule_based/audit`  
**Vai trò:** Agent 01 — Biomedical Data Researcher & Reproducibility Specialist  
**Môi trường phần cứng & Hệ điều hành:** Windows 10/11, CPU x64  
**Python Runtime:** Python 3.13.9 (MSC v.1944 64 bit)  

---

## 1. Phiên bản Thư viện Sử dụng

```
pandas >= 2.0.0
numpy >= 1.24.0
scipy >= 1.10.0
scikit-learn >= 1.2.0
```

---

## 2. Quy trình và Lệnh tái lập kết quả

Để tái lập $100\%$ toàn bộ kết quả kiểm định, các bảng số liệu CSV và các bài kiểm thử:

### Bước 1: Tải dữ liệu tham chiếu
```powershell
python rule_based/audit/scripts/fetch_reference_data.py
```
*Kết quả:* Tải `hypothyroid.data` (SHA-256: `ffba466e9844cf7d6d8fde1f89209c6ab1d583c865abb449bb6ab8c70875f4c4`) và `hypothyroid.names`.

### Bước 2: Chạy toàn bộ quy trình kiểm định và phân tích
```powershell
python rule_based/audit/scripts/run_all_audits.py
```
*Kết quả:* Tự động thực thi tuần tự:
1. `parse_allhypo.py`: Trích xuất 2800 train và 972 test.
2. `audit_comparison.py`: Tạo `dataset_comparison.csv`, `feature_mapping.csv`, phân tích FTI và ngưỡng biên.
3. `audit_leakage.py`: Tạo `overlap_matrix.csv`, `exact_matches.csv`, `ambiguous_matches.csv`, `exclusion_candidates.csv`.
4. `evaluate_c5_rules.py`: Tạo `individual_rule_metrics.csv` và `ruleset_metrics.csv`.

### Bước 3: Chạy toàn bộ Unit Tests & Boundary Tests
```powershell
python rule_based/audit/tests/run_all_tests.py
```
*Kết quả:* 12/12 bài test đạt trạng thái OK (100% Pass).

---

## 3. Mã băm toàn vẹn (Integrity Hashes)

| Tên tệp | Vị trí | Mã SHA-256 |
|:---|:---|:---|
| `hypothyroid.data` | `rule_based/audit/raw/` | `ffba466e9844cf7d6d8fde1f89209c6ab1d583c865abb449bb6ab8c70875f4c4` |
| `hypothyroid.names` | `rule_based/audit/raw/` | `686ba47a937f812e70240eab449cbe571bbd060ce49424dc7bd7d325ed8cd690` |
| `c5_rules_spec.json` | `rule_based/audit/sources/` | Được kiểm tra qua unit test |
