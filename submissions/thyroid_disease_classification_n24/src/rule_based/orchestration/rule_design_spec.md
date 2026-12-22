# ĐẶC TẢ THIẾT KẾ KIẾN TRÚC MODULE RULE-BASED (`rule_design_spec.md`)

**Mã tài liệu:** `SPEC-RULE-ARCH-01`  
**Dự án:** Thyroid-CDSS  
**Module:** `rule_based`  
**Vai trò phụ trách:** Rule Engineer (`@engineer`)  
**Giai đoạn:** Giai đoạn 1 — Kiểm định dữ liệu & Thiết kế kiến trúc (Chờ phê duyệt trước khi triển khai Giai đoạn 2)  
**Ngôn ngữ:** Tiếng Việt (giữ nguyên thuật ngữ chuyên ngành và tên định danh mã nguồn tiếng Anh)

---

## 1. Mục tiêu và Ràng buộc tuân thủ

Tài liệu này trình bày kết quả xác minh độc lập đặc tả 9 quy tắc C5.0, cơ chế suy luận, và thiết kế kiến trúc phần mềm cho hai thành phần cốt lõi của Giai đoạn 2: `DataAdapter` (`rule_based/data_adapter.py`) và `RuleEngine` (`rule_based/rule_engine.py`).

**Ràng buộc Human-in-the-Loop:** Theo quy định tại `AGENTS.md` (Mục 9) và `rule_based/AGENTS.md` (Mục 5, 12), **chưa được phép viết mã nguồn sản xuất (`data_adapter.py`, `rule_engine.py`)** cho đến khi Giai đoạn 1 hoàn tất kiểm định, được `@verifier` xác nhận và được Người nghiên cứu phê duyệt chính thức.

---

## 2. Xác minh 9 quy tắc C5.0 gốc

### 2.1 Nguồn gốc và tính toàn vẹn đặc tả
Đối chiếu `rule_based/audit/sources/c5_rules_spec.json` và `rule_based/audit/reports/rule_implementation_report.md` với tài liệu gốc *See5 / C5.0: An Informal Tutorial* (Ross Quinlan, `https://www2.cs.uh.edu/~ceick/ai/C5-Tutorial.html#RULESETS`):
- **Lệnh sinh luật gốc:** `c5.0 -f hypothyroid -r`
- **Số lượng luật:** 9 quy tắc (rút gọn từ cây quyết định 16 lá).
- **Lớp mặc định (`default_class`):** `negative`.
- **Tập thuộc tính yêu cầu (6 thuộc tính):** `thyroid surgery`, `on thyroxine`, `TSH`, `TT4`, `FTI`, `T3`.

### 2.2 Bảng kiểm chứng từng quy tắc và độ tin cậy (Confidence)
Trong See5/C5.0, độ tin cậy của luật được ước lượng theo công thức Laplace:
$$\text{Confidence} = \frac{n - m + 1}{n + 2}$$
trong đó $n$ là `support` (số ca thỏa mãn điều kiện luật) và $m$ là `errors` (số ca phân loại sai). Kiểm tra lại toàn bộ 9 luật:

| Rule ID | Target Class | Điều kiện logic (Toán tử & Ngưỡng) | Support / Errors ($n/m$) | Lift | Confidence công bố | Laplace $\frac{n-m+1}{n+2}$ | Trạng thái |
|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **1** | `primary` | `thyroid surgery == 'f'` $\land$ `TSH > 6.0` $\land$ `TT4 <= 37.0` | `31 / 0` | `42.7` | `0.970` | `32/33 = 0.9697` | **PASS** |
| **2** | `primary` | `TSH > 6.0` $\land$ `FTI <= 65.0` | `63 / 6` | `39.3` | `0.892` | `58/65 = 0.8923` | **PASS** |
| **3** | `compensated` | `on thyroxine == 'f'` $\land$ `thyroid surgery == 'f'` $\land$ `TSH > 6.0` $\land$ `TT4 <= 153.0` $\land$ `FTI > 65.0` | `141 / 1` | `17.7` | `0.986` | `141/143 = 0.9860` | **PASS** |
| **4** | `compensated` | `thyroid surgery == 'f'` $\land$ `TSH > 6.0` $\land$ `TSH <= 22.0` $\land$ `T3 <= 2.3` $\land$ `TT4 > 61.0` | `114 / 24` | `14.1` | `0.784` | `91/116 = 0.7845` | **PASS** |
| **5** | `negative` | `TSH <= 6.0` | `2225 / 2` | `1.1` | `0.999` | `2224/2227 = 0.9987` | **PASS** |
| **6** | `negative` | `on thyroxine == 't'` $\land$ `FTI > 65.0` | `296 / 0` | `1.1` | `0.997` | `297/298 = 0.9966` | **PASS** |
| **7** | `negative` | `TT4 > 153.0` | `240 / 0` | `1.1` | `0.996` | `241/242 = 0.9959` | **PASS** |
| **8** | `negative` | `TSH <= 22.0` $\land$ `T3 > 2.3` $\land$ `TT4 > 61.0` | `531 / 16` | `1.1` | `0.968` | `516/533 = 0.9681` | **PASS** |
| **9** | `negative` | `thyroid surgery == 't'` | `38 / 2` | `1.0` | `0.925` | `37/40 = 0.9250` | **PASS** |

**Xác minh danh mục ngưỡng (Thresholds):**
- `TSH`: `6.0` (`>`, `<=`), `22.0` (`<=`)
- `TT4`: `37.0` (`<=`), `61.0` (`>`), `153.0` (`<=`, `>`)
- `T3`: `2.3` (`<=`, `>`)
- `FTI`: `65.0` (`<=`, `>`)
- `thyroid surgery`: `'f'`, `'t'` (`==`)
- `on thyroxine`: `'f'`, `'t'` (`==`)

---

## 3. Xác minh ngữ nghĩa suy luận (Inference Semantics)

### 3.1 Quy trình suy luận chuẩn
1. **Unordered Ruleset:** Toàn bộ 9 quy tắc được đánh giá độc lập trên từng bản ghi; thứ tự quy tắc không làm dừng sớm quá trình khớp luật.
2. **Đánh giá điều kiện & Dữ liệu thiếu:**
   - Một quy tắc chỉ kích hoạt khi **tất cả** các điều kiện của nó đều thỏa mãn.
   - Nếu bất kỳ thuộc tính nào trong điều kiện có giá trị thiếu (`None` / `NaN` / `?`), điều kiện đó trả về `False` (không tự suy đoán hoặc nội suy giá trị thiếu).
3. **Confidence-Weighted Voting:**
   - Mỗi quy tắc được kích hoạt cộng trọng số bằng chính `confidence` của nó vào tổng điểm của `target_class`:
     $$\text{Score}(C) = \sum_{R_i \text{ kích hoạt}, \text{target}(R_i) = C} \text{Confidence}(R_i)$$
   - Lớp thắng cuộc là lớp có $\text{Score}(C)$ lớn nhất.
4. **Tie-Breaking (Phá hòa phiếu):**
   - Nếu hai hoặc nhiều lớp có cùng $\text{Score}(C)$ cao nhất, chọn lớp sở hữu quy tắc đơn lẻ kích hoạt có `confidence` cao nhất (`highest_confidence_class`).
   - Nếu vẫn bằng nhau (trường hợp cực hiếm khi cả tổng điểm và max confidence đều trùng), áp dụng chính sách tất định bậc 3 duy nhất: ưu tiên `default_class` (`"negative"`) trước, sau đó theo thứ tự lớp cố định `("negative", "compensated", "primary")` (tức khóa sắp xếp bậc 3 là `CLASS_PRIORITY = {"negative": 3, "compensated": 2, "primary": 1}` giảm dần), và gắn cờ `tie_broken = True`.
   - *Lưu ý kiểm định:* Tài liệu hướng dẫn See5 Tutorial mô tả rõ cơ chế weighted voting và default class fallback, trong khi quy tắc tie-breaking theo `highest_confidence_class` là đặc tả tường minh của dự án (`c5_rules_spec.json` & `rule_implementation_report.md`). Ngoài ra, script audit hiện tại (`rule_based/audit/scripts/evaluate_c5_rules.py` dòng 73) mới chỉ sắp xếp theo tổng điểm `votes.items()` mà chưa cài đặt bước tie-breaking theo max confidence — điểm này cần được sửa dứt điểm trong `RuleEngine` của Giai đoạn 2.
5. **Default Class Fallback:**
   - Khi không có quy tắc nào trong 9 quy tắc kích hoạt, hệ thống trả về `predicted_class = "negative"` và gắn cờ `is_default = True`.
   - Theo `rule_based/AGENTS.md` Mục 9, dự đoán mặc định **không** được coi là bằng chứng xác nhận lâm sàng.

---

## 4. Thiết kế kiến trúc phần mềm (Giai đoạn 2)

### 4.1 Cấu trúc file mục tiêu (tuân thủ `rule_based/AGENTS.md` Mục 10)
```text
rule_based/
├── c5_original_rules.json      # Bản sao chuẩn hóa của 9 quy tắc + metadata nguồn
├── feature_mapping.json        # Cấu hình ánh xạ tên cột, boolean, nhãn bệnh
├── data_adapter.py             # Chuẩn hóa đầu vào & tính FTI (calculated vs recorded)
├── rule_engine.py              # Bộ suy luận 9 quy tắc độc lập, bất biến trạng thái
├── evaluate_rules.py           # Script đánh giá sử dụng DataAdapter + RuleEngine
├── README.md                   # Hướng dẫn sử dụng & kiểm thử module
└── tests/                      # Unit tests, boundary tests, integration tests
```

### 4.2 Nguyên tắc thiết kế cốt lõi
- **Zero Hardcoded Absolute Paths:** Mọi đường dẫn mặc định tới cấu hình nội bộ (`c5_original_rules.json`, `feature_mapping.json`) phải dùng `Path(__file__).resolve().parent / ...`. Mọi đường dẫn dữ liệu đầu vào (`data/allhypo.data`, `data/allhypo.test`) được truyền qua tham số hàm/constructor (`Path | str`).
- **Tách biệt cấu hình và logic:** Luật và bảng ánh xạ nằm ở JSON; mã Python không hardcode ngưỡng hay tên cột đặc thù.
- **Không làm biến đổi dữ liệu gốc:** `DataAdapter` chỉ đọc và trả về cấu trúc dữ liệu chuẩn hóa mới, không ghi đè file dữ liệu trong `data/`.
- **Không dùng dữ liệu đã chuẩn hóa của ML:** Không nhận dữ liệu đã qua `StandardScaler`, `log-transform`, hay `imputation` của pipeline ML.

### 4.3 Thiết kế giao diện `DataAdapter` (`rule_based/data_adapter.py`)

#### Cấu trúc dữ liệu đầu ra (`AdaptedRecord`)
```python
@dataclass(frozen=True)
class AdaptedRecord:
    record_id: Optional[str]          # patient_id tách từ <class>.|<id> hoặc None
    features: dict[str, Any]          # Khóa theo tên chuẩn C5.0: "thyroid surgery", "on thyroxine", "TSH", "TT4", "T3", "FTI"
    c5_target: Optional[str]          # "primary" | "compensated" | "negative" | "out_of_scope" | None
    diagnosis_raw: Optional[str]      # Nhãn gốc trước khi ánh xạ
    fti_mode: Literal["calculated", "recorded"]
    fti_source: Literal["calculated", "recorded_fallback", "recorded", "missing"]
    missing_required_attrs: tuple[str, ...]
```

#### Giao diện lớp `DataAdapter`
- `__init__(self, mapping_path: Path | str | None = None, fti_mode: Literal["calculated", "recorded"] = "calculated", fallback_to_recorded_fti: bool = True)`
  - Kiểm tra `fti_mode` hợp lệ (`"calculated"` hoặc `"recorded"`).
  - Nạp `feature_mapping.json` (mặc định `Path(__file__).resolve().parent / "feature_mapping.json"`).
- `adapt_record(self, raw_record: Mapping[str, Any]) -> AdaptedRecord`
  - Hỗ trợ cả tên cột Allhypo (`thyroid_surgery`, `on_thyroxine`) và tên chuẩn C5.0 (`thyroid surgery`, `on thyroxine`).
  - Chuẩn hóa boolean: `'t'`/`'y'`/`True` $\rightarrow$ `'t'`; `'f'`/`'n'`/`False` $\rightarrow$ `'f'`; `'?'`/`None`/`NaN` $\rightarrow$ `None`.
  - Ép kiểu số thực (`float`) cho `TSH`, `TT4`, `T3`, `T4U`, `FTI`; giá trị `'?'`, rỗng, `NaN`, hoặc `inf` $\rightarrow$ `None`.
  - Xử lý **FTI theo 2 chế độ**:
    - `fti_mode == "calculated"`: nếu `TT4 is not None` và `T4U is not None` và `T4U > 0`, tính `FTI = TT4 / T4U` (`fti_source = "calculated"`); ngược lại nếu `fallback_to_recorded_fti=True` và `FTI` ghi sẵn hợp lệ thì dùng `FTI` ghi sẵn (`fti_source = "recorded_fallback"`), nếu không thì `None` (`fti_source = "missing"`).
    - `fti_mode == "recorded"`: dùng trực tiếp `FTI` ghi sẵn (`fti_source = "recorded"` nếu có, `"missing"` nếu thiếu).
  - Ánh xạ nhãn bệnh nếu có trường `diagnosis` / `diagnosis_raw`: tách `<class>.|<id>`, ánh xạ `primary hypothyroid` $\rightarrow$ `primary`, `compensated hypothyroid` $\rightarrow$ `compensated`, `negative` $\rightarrow$ `negative`, `secondary hypothyroid` $\rightarrow$ `out_of_scope`.
- `load_allhypo_file(self, filepath: Path | str) -> list[AdaptedRecord]`
  - Đọc file `.data`/`.test` 30 cột, kiểm tra số cột hợp lệ, chuyển từng dòng qua `adapt_record`.
- `adapt_dataframe(self, df: pd.DataFrame) -> list[AdaptedRecord]`
  - Chuyển đổi DataFrame đầu vào thành danh sách `AdaptedRecord`.

### 4.4 Thiết kế giao diện `RuleEngine` (`rule_based/rule_engine.py`)

#### Cấu trúc dữ liệu đầu ra (`RulePrediction`)
```python
@dataclass(frozen=True)
class RulePrediction:
    predicted_class: str                          # "primary" | "compensated" | "negative"
    is_default: bool                              # True nếu 0 quy tắc kích hoạt
    triggered_rule_ids: tuple[int, ...]           # Danh sách rule_id kích hoạt
    triggered_rules: tuple[dict[str, Any], ...]   # Chi tiết từng luật kích hoạt (rule_id, target_class, confidence)
    class_scores: dict[str, float]                # Tổng confidence theo từng lớp
    max_rule_confidence: dict[str, float]         # Confidence đơn lẻ cao nhất theo từng lớp
    has_conflict: bool                            # True nếu >= 2 lớp khác nhau cùng được bỏ phiếu
    tie_broken: bool                              # True nếu xảy ra hòa tổng điểm và phải dùng tie-breaker
    missing_attributes: tuple[str, ...]           # Các thuộc tính trong nhóm 6 thuộc tính bị thiếu
    evidence_status: Literal["RULE_TRIGGERED", "DEFAULT_FALLBACK"]
```

#### Giao diện lớp `RuleEngine`
- `__init__(self, rules_path: Path | str | None = None)`
  - Nạp `c5_original_rules.json` (mặc định `Path(__file__).resolve().parent / "c5_original_rules.json"`).
  - Kiểm tra tính toàn vẹn cấu hình: đủ 9 luật, toán tử thuộc `{"==", ">", "<=", "<", ">="}`, `default_class == "negative"`, `0 < confidence <= 1.0`, và `conditions` không rỗng (`len(conditions) > 0`).
- `predict(self, record: AdaptedRecord | Mapping[str, Any]) -> RulePrediction`
  - Nếu đầu vào là `Mapping`, tự động lấy `features` theo chuẩn 6 thuộc tính.
  - Đánh giá độc lập 9 quy tắc qua `_match_rule(features, rule)`.
  - Nếu không có luật nào khớp $\rightarrow$ trả về `predicted_class = self.default_class`, `is_default = True`, `evidence_status = "DEFAULT_FALLBACK"`.
  - Nếu có luật khớp $\rightarrow$ tính `class_scores` và `max_rule_confidence`, sắp xếp theo khóa 3 bậc `(class_scores[c], max_rule_confidence[c], CLASS_PRIORITY[c])` giảm dần với `CLASS_PRIORITY = {"negative": 3, "compensated": 2, "primary": 1}` để chọn lớp thắng cuộc tất định (ghi nhận `has_conflict` và `tie_broken` nếu có).
- `predict_batch(self, records: Iterable[AdaptedRecord | Mapping[str, Any]]) -> list[RulePrediction]`
  - Thực thi `predict` trên tập bản ghi, giữ nguyên thứ tự.
- Các hàm thuần (pure helper methods) phục vụ Unit Test độc lập:
  - `evaluate_condition(value: Any, operator: str, threshold: Any) -> bool`
  - `match_rule(features: Mapping[str, Any], rule: Mapping[str, Any]) -> bool`
  - `aggregate_votes(triggered_rules: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, float], dict[str, float], bool, bool]`

---

## 5. Điểm mở và Khuyến nghị cho Giai đoạn 2

1. **Sửa lỗi thiếu tie-breaking ở script audit cũ:** `evaluate_c5_rules.py` chưa xử lý tie-breaking theo `highest_confidence_class`; `RuleEngine` sẽ cài đặt tường minh tiêu chí này và kiểm thử bằng unit test chuyên biệt.
2. **Đóng gói `c5_original_rules.json` và `feature_mapping.json`:** Sao chép nguyên trạng đặc tả đã kiểm định từ `rule_based/audit/sources/c5_rules_spec.json` sang `rule_based/c5_original_rules.json` sau khi được phê duyệt.
3. **Chính sách FTI mặc định:** Khuyến nghị đặt `fti_mode="calculated"` (với `fallback_to_recorded_fti=True`) làm mặc định cho dữ liệu Allhypo dựa trên kết quả kiểm định FTI của Giai đoạn 1, đồng thời luôn hỗ trợ `fti_mode="recorded"` để đối chiếu tái lập.
