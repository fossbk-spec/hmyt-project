# Báo cáo Kiểm định Kiểm thử (Test Audit) & Kế hoạch Kiểm thử Giai đoạn 2

**Vai trò:** Test Engineer (`@tester`)  
**Phạm vi:** `rule_based/audit/tests/` (`run_all_tests.py`, `test_parser.py`, `test_leakage_detector.py`, `test_rules_logic.py`) và đối chiếu với mã nguồn thực thi (`parse_allhypo.py`, `audit_leakage.py`, `evaluate_c5_rules.py`, `c5_rules_spec.json`).

---

## 1. Kết quả Thực thi Bộ Kiểm thử Hiện có

Thực thi lệnh `python rule_based/audit/tests/run_all_tests.py` từ thư mục gốc dự án:

- **Trạng thái:** `OK` (mã thoát `0`).
- **Tổng số test:** `12` test cases, chạy trong `0.486s` (`12 PASS`, `0 FAIL`, `0 ERROR`).
- **Cảnh báo ghi nhận:** `FutureWarning` tại `rule_based/audit/scripts/parse_allhypo.py:57` (`df[col].replace('?', np.nan)` gây downcasting ngầm định trong pandas).

| File kiểm thử | Lớp kiểm thử | Số test | Kết quả | Nội dung kiểm tra hiện tại |
|---|---|---:|---|---|
| `test_parser.py` | `TestAllhypoParser` | 4 | PASS | Số dòng (`2800` train / `972` test), sự tồn tại của 31 cột, `patient_id` tại dòng `0`, tập nhãn hợp lệ và số ca `secondary hypothyroid` (`2` train / `0` test). |
| `test_leakage_detector.py` | `TestLeakageDetector` | 3 | PASS | Chuẩn hóa giá trị (`?`, `None`, `nan`, `41.0`, `'41'`, `' F '`), tính tất định của SHA-256 fingerprint, tính độc lập của fingerprint với `diagnosis` và `patient_id`. |
| `test_rules_logic.py` | `TestRulesLogicAndBoundary` | 5 | PASS | Biên Rule 1 (`TSH=6.0/6.01`, `TT4=37.0/37.01`), biên Rule 5 (`TSH=6.0/0.1/6.01`), Rule 2 với `calculated_FTI` (`60.0` vs `70.0`), fallback mặc định (`negative`) khi thiếu dữ liệu, và kịch bản Rule 1 + Rule 2 cùng kích hoạt. |
| `run_all_tests.py` | — | — | PASS | Khám phá và chạy `test_*.py` với `unittest` (`verbosity=2`). |

---

## 2. Đánh giá Độ bao phủ (Coverage Audit) theo 5 Nhóm Yêu cầu

### 2.1. Giá trị biên cho toàn bộ ngưỡng liên tục (7 ngưỡng trên 4 thuộc tính)

Đối chiếu với `rule_based/audit/sources/c5_rules_spec.json`:

| Thuộc tính | Ngưỡng | Toán tử & Quy tắc liên quan | Hiện trạng kiểm thử | Đánh giá |
|---|---:|---|---|---|
| `TSH` | `6.0` | `> 6.0` (R1, R2, R3, R4); `<= 6.0` (R5) | Đã test tại R1 và R5 (`6.0` vs `6.01`). Chưa test tại R2, R3, R4. | **CHƯA ĐẦY ĐỦ** |
| `TSH` | `22.0` | `<= 22.0` (R4, R8) | Chưa có test nào (`22.0` vs `22.01`). | **THIẾU HOÀN TOÀN** |
| `TT4` | `37.0` | `<= 37.0` (R1) | Đã test tại R1 (`37.0` vs `37.01`). | **ĐẠT (R1)** |
| `TT4` | `61.0` | `> 61.0` (R4, R8) | Chưa có test nào (`61.0` vs `61.01`). | **THIẾU HOÀN TOÀN** |
| `TT4` | `153.0` | `<= 153.0` (R3); `> 153.0` (R7) | Chưa có test nào (`153.0` vs `153.01`). | **THIẾU HOÀN TOÀN** |
| `T3` | `2.3` | `<= 2.3` (R4); `> 2.3` (R8) | Chưa có test nào (`2.3` vs `2.31`). | **THIẾU HOÀN TOÀN** |
| `FTI` | `65.0` | `<= 65.0` (R2); `> 65.0` (R3, R6) | `test_rule_2_with_calculated_fti` chỉ test `60.0` vs `70.0`, chưa test đúng biên `65.0` vs `65.01` cho R2, R3, R6. | **THIẾU BIÊN** |

**Tổng kết theo từng quy tắc:** Chỉ có 3/9 quy tắc (Rule 1, Rule 2, Rule 5) có unit test; **6/9 quy tắc (Rule 3, 4, 6, 7, 8, 9) chưa có bất kỳ unit test nào**.

### 2.2. Điều kiện phân loại (Categorical Condition Matching)

- `thyroid surgery == 'f'` (R1, R3, R4): chỉ mới được kiểm tra gián tiếp ở R1.
- `thyroid surgery == 't'` (R9, và điều kiện phủ định cho R1, R3, R4): **chưa kiểm thử**.
- `on thyroxine == 'f'` (R3) và `on thyroxine == 't'` (R6): **chưa kiểm thử**.
- Các trường hợp chuẩn hóa chuỗi (`'F'`, `'T'`, khoảng trắng `' f '`) và giá trị ngoại lệ (`'?'`, `None`, `'y'`, `'n'`): **chưa kiểm thử**.

### 2.3. Xử lý dữ liệu thiếu (Missing Value Handling)

- Hiện tại chỉ có `test_default_fallback` truyền `TSH: np.nan, TT4: np.nan`.
- **Các khoảng trống chưa kiểm thử:**
  - Thiếu `TSH` (`NaN`) đơn lẻ: các quy tắc R1–R5, R8 phải trả về `False`, nhưng R6, R7, R9 vẫn có thể kích hoạt nếu đủ điều kiện.
  - Thiếu `TT4` (`NaN`) đơn lẻ: R1, R3, R4, R7, R8 phải trả về `False`; trong chế độ `calculated_FTI`, `FTI` cũng thành `NaN` nên R2, R6 phải trả về `False`.
  - Thiếu `T3` (`NaN`): R4, R8 trả về `False`.
  - Thiếu `FTI` (`NaN`) trong chế độ `recorded_FTI`: R2, R3, R6 trả về `False`.
  - Thiếu `T4U` (`NaN`) hoặc `T4U <= 0` (ví dụ `T4U = 0.0` gây nguy cơ chia cho 0) trong chế độ `calculated_FTI`: phải an toàn trả về `NaN` và điều kiện `FTI` trả về `False`.
  - Thiếu biến phân loại (`np.nan` hoặc `'?'`) ở `thyroid_surgery` và `on_thyroxine`.

### 2.4. Giải quyết xung đột bỏ phiếu và hòa phiếu (Voting Conflict & Tie-Breaking)

- **Phát hiện sai lệch trong test hiện có:** `test_conflict_voting_resolution` kích hoạt Rule 1 (`primary`, confidence `0.970`) và Rule 2 (`primary`, confidence `0.892`). Cả hai quy tắc cùng dự đoán lớp `primary`, nên `has_conflict` thực chất là `False` — **bài test này chưa kiểm thử xung đột khác lớp (inter-class conflict)**.
- **Phát hiện lỗ hổng logic trong `evaluate_c5_rules.py:73-74`:**
  - `c5_rules_spec.json` quy định `"tie_breaking": "highest_confidence_class"`.
  - Tuy nhiên, hàm `predict_single_row` trong `evaluate_c5_rules.py` chỉ sắp xếp `sorted(votes.items(), key=lambda x: x[1], reverse=True)` mà **chưa triển khai cơ chế phá hòa theo confidence đơn lẻ cao nhất** (khi tổng điểm bằng nhau, kết quả hiện phụ thuộc vào thứ tự chèn dict / thứ tự `rule_id`).
- Chưa có test cho các cặp xung đột khác lớp (ví dụ `primary` vs `compensated`, `compensated` vs `negative`, `primary` vs `negative`) và kịch bản tổng vote bằng nhau (tie-breaking).

### 2.5. Fallback về lớp mặc định (`negative`)

- `test_default_fallback` chỉ kiểm tra fallback khi dữ liệu bị thiếu (`NaN`).
- **Chưa kiểm thử** trường hợp bản ghi có giá trị không `NaN` nhưng không khớp bất kỳ quy tắc nào trong 9 quy tắc (ví dụ `thyroid_surgery='f'`, `on_thyroxine='?'`, `TSH=10.0`, `TT4=50.0`, `FTI=70.0`, `T3=2.5`).

---

## 3. Các Khoảng trống Khác trong `test_parser.py`, `test_leakage_detector.py`, `run_all_tests.py`

1. **`test_parser.py`:**
   - `test_patient_id_extraction` chỉ kiểm tra `iloc[0]`, chưa kiểm tra toàn bộ 2800 + 972 dòng và nhánh không có `.|` trong `parse_allhypo.py:43-47`.
   - Chưa kiểm thử `compute_file_sha256`, ngoại lệ `ValueError` khi dòng không đủ 30 cột, chuyển đổi `'?' -> np.nan` cho cột liên tục, và ánh xạ `'y'/'n' -> 't'/'f'` cho cột nhị phân.
2. **`test_leakage_detector.py`:**
   - Chưa kiểm thử chuỗi rỗng `''`, chuỗi toàn khoảng trắng `'   '`, làm tròn số thực biên trong `normalize_val` (`f"{f:.2f}"`).
   - Chưa kiểm thử tính nhạy của fingerprint (thay đổi 1 feature phải đổi hash) và chưa có test tích hợp cho `run_leakage_audit` (11 overlap fingerprints, 0 ambiguous matches, 108 exclusion candidates).
3. **`run_all_tests.py` & khả năng chạy độc lập:**
   - Phụ thuộc đường dẫn tương đối (`rule_based/audit/scripts`, `data/allhypo.data`), sẽ lỗi nếu chạy từ thư mục khác ngoài root dự án.

---

## 4. Kế hoạch Kiểm thử Giai đoạn 2 (Phase 2 Test Plan)

Khi Giai đoạn 1 được phê duyệt và Giai đoạn 2 triển khai `rule_based/data_adapter.py`, `rule_based/rule_engine.py`, `rule_based/c5_original_rules.json`, `rule_based/feature_mapping.json`, bộ test mới trong `rule_based/tests/` sẽ bao gồm:

### 4.1. `test_data_adapter.py` (Unit Tests cho `DataAdapter`)
- Kiểm tra ánh xạ tên thuộc tính từ schema Allhypo (`thyroid_surgery`, `on_thyroxine`, `TSH`, `TT4`, `T3`, `T4U`, `FTI`) sang schema của Rule Engine mà không phụ thuộc đường dẫn tuyệt đối.
- Kiểm tra xử lý `'?'`, `None`, `np.nan`, chuẩn hóa chữ hoa/thường và khoảng trắng cho biến phân loại.
- Kiểm tra hai chế độ FTI và cơ chế fallback (đặc biệt trên 4 bản ghi Allhypo có `FTI` ghi sẵn nhưng thiếu `TT4`/`T4U`, gồm `patient_id`: `2289`, `3304`, `705`, `3167`):
  - `recorded`: lấy nguyên giá trị `FTI` ghi sẵn (`fti_source="recorded"`).
  - `calculated` với `fallback_to_recorded_fti=True`: tính `TT4 / T4U` khi cả hai hợp lệ và `T4U > 0` (`fti_source="calculated"`); khi thiếu `TT4`, thiếu `T4U`, `T4U == 0` hoặc `T4U < 0` nhưng có `FTI` ghi sẵn thì fallback về `FTI` ghi sẵn (`fti_source="recorded_fallback"`); nếu không có cả `FTI` ghi sẵn thì trả về `NaN` (`fti_source="missing"`).
  - `calculated` với `fallback_to_recorded_fti=False`: khi thiếu `TT4`, thiếu `T4U`, `T4U == 0` hoặc `T4U < 0` thì bắt buộc trả về `NaN` (`fti_source="missing"`), kể cả khi có `FTI` ghi sẵn.
- Kiểm tra xử lý ngoại lai không nằm trong 6 thuộc tính quy tắc: ví dụ bản ghi `age=455.0` (`patient_id=861` trong `allhypo.data`) không gây lỗi hay làm sai lệch quá trình chuyển đổi/suy luận.
- Kiểm tra không sử dụng dữ liệu đã chuẩn hóa/scale từ pipeline ML.

### 4.2. `test_rule_engine_boundaries.py` (Boundary & Rule-by-Rule Tests cho cả 9 quy tắc)
- **Rule 1 (`primary`, 0.970):** `thyroid surgery == 'f'`, `TSH = 6.0` (FAIL) vs `6.01` (PASS), `TT4 = 37.0` (PASS) vs `37.01` (FAIL).
- **Rule 2 (`primary`, 0.892):** `TSH = 6.0` (FAIL) vs `6.01` (PASS), `FTI = 65.0` (PASS) vs `65.01` (FAIL) ở cả 2 chế độ `recorded` và `calculated`.
- **Rule 3 (`compensated`, 0.986):** `on thyroxine == 'f'` vs `'t'`, `thyroid surgery == 'f'` vs `'t'`, `TSH = 6.0` vs `6.01`, `TT4 = 153.0` (PASS) vs `153.01` (FAIL), `FTI = 65.0` (FAIL) vs `65.01` (PASS).
- **Rule 4 (`compensated`, 0.784):** `thyroid surgery == 'f'` vs `'t'`, `TSH` tại hai biên `6.0`/`6.01` và `22.0`/`22.01`, `T3 = 2.3` (PASS) vs `2.31` (FAIL), `TT4 = 61.0` (FAIL) vs `61.01` (PASS).
- **Rule 5 (`negative`, 0.999):** `TSH = 6.0` (PASS) vs `6.01` (FAIL).
- **Rule 6 (`negative`, 0.997):** `on thyroxine == 't'` vs `'f'`, `FTI = 65.0` (FAIL) vs `65.01` (PASS).
- **Rule 7 (`negative`, 0.996):** `TT4 = 153.0` (FAIL) vs `153.01` (PASS).
- **Rule 8 (`negative`, 0.968):** `TSH = 22.0` (PASS) vs `22.01` (FAIL), `T3 = 2.3` (FAIL) vs `2.31` (PASS), `TT4 = 61.0` (FAIL) vs `61.01` (PASS).
- **Rule 9 (`negative`, 0.925):** `thyroid surgery == 't'` (PASS) vs `'f'` (FAIL).

### 4.3. `test_rule_engine_inference.py` (Missing Values, Conflicts, Tie-Breaking & Fallback)
- **Missing values:** Kiểm tra từng biến thiếu riêng lẻ (`TSH`, `TT4`, `T3`, `FTI`, `T4U`, `thyroid_surgery`, `on_thyroxine`) và kiểm tra quy tắc không phụ thuộc vào biến thiếu vẫn kích hoạt bình thường.
- **Voting & Inter-class Conflict:**
  - Kịch bản `has_conflict == True` với tổng confidence nghiêng về lớp thắng (ví dụ Rule 3 `compensated` 0.986 vs Rule 6 `negative` 0.997; hoặc Rule 4 `compensated` 0.784 vs Rule 6 `negative` 0.997).
  - Kịch bản nhiều quy tắc cùng lớp cộng dồn điểm thắng một quy tắc đơn lẻ khác lớp.
- **Tie-Breaking (Bậc 2 & Bậc 3):**
  - Bậc 2: Kịch bản tổng confidence hai lớp bằng nhau nhưng single-rule confidence khác nhau (sử dụng spec giả lập trong unit test), xác minh lớp có **single-rule confidence cao nhất** thắng và `tie_broken == True`.
  - Bậc 3: Kịch bản cả tổng confidence lẫn max single-rule confidence đều bằng nhau giữa hai lớp, xác minh `RuleEngine` áp dụng chính sách phá hòa bậc 3 tất định (ưu tiên `default_class` / thứ tự lớp cố định theo `rule_design_spec.md`) và không phụ thuộc vào thứ tự luật trong JSON.
- **Outlier & Default Fallback:** Kiểm tra bản ghi ngoại lai `age=455.0` (`patient_id=861`), trường hợp thiếu dữ liệu và trường hợp bản ghi đầy đủ giá trị số nhưng không khớp quy tắc nào đều trả về `negative` với `is_default == True` và `triggered_rule_ids == []`.

### 4.4. `test_integration_parity.py` (Kiểm thử Hồi quy & Tái lập)
- Đối chiếu đầu ra của `RuleEngine` mới với `evaluate_c5_rules.py` trên tập `allhypo_test` (972 bản ghi) ở cả hai chế độ `recorded_FTI` và `calculated_FTI`, đảm bảo tái lập chính xác các chỉ số `ruleset_metrics.csv` (trừ các ca hòa phiếu nếu có sau khi sửa lỗi tie-breaking).
- **Lưu ý quan trọng về Parity:** Ở chế độ `calculated_FTI`, đối chiếu parity với `evaluate_c5_rules.py` chỉ khớp trên 4 bản ghi thiếu `TT4`/`T4U` (`2289`, `3304`, `705`, `3167`) khi chạy `DataAdapter` với `fallback_to_recorded_fti=False` (vì `evaluate_c5_rules.py` không có fallback về `FTI` ghi sẵn). Cần kiểm thử riêng biệt sự khác biệt có chủ đích khi bật `fallback_to_recorded_fti=True`.
