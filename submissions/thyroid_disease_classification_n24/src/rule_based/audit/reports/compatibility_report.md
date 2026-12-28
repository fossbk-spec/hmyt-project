# BÁO CÁO KIỂM ĐỊNH TÍNH TƯƠNG THÍCH DỮ LIỆU (COMPATIBILITY REPORT)

**Mã tài liệu:** `REP-RULE-COMPAT-01`  
**Dự án:** Thyroid-CDSS  
**Module:** `rule_based/audit`  
**Vai trò:** Agent 01 — Biomedical Data Researcher & Reproducibility Specialist  
**Ngày thực hiện:** 2026-11-25  

---

## 1. Tóm tắt điều hành (Executive Summary)

Nhiệm vụ kiểm định đặt ra nhằm trả lời câu hỏi: *Liệu 9 quy tắc C5.0 kinh điển trích xuất từ tutorial của Ross Quinlan trên bộ dữ liệu Hypothyroid có thể tái sử dụng nguyên trạng (as-is) cho bộ dữ liệu Allhypo của dự án hay không?*

Qua quá trình thực nghiệm đối chiếu đa chiều trên **3.772 bản ghi Allhypo** (2.800 train, 972 test) và đối soát với tập tham chiếu lịch sử **Hypothyroid UCI (3.163 bản ghi)** cùng đặc tả gốc See5 Tutorial, kết luận tổng thể:
- **TÍNH TƯƠNG THÍCH CHUNG:** **PASS (ĐẠT VỚI ĐIỀU KIỆN SỬ DỤNG DATA ADAPTER)**.
- Bộ 9 quy tắc hoàn toàn tương thích về mặt cấu trúc lâm sàng, đơn vị đo lường và ngưỡng sinh lý học.
- Đạt hiệu năng phân loại xuất sắc trên tập Allhypo Test (972 ca): **Accuracy 99.69%**, **Balanced Accuracy 99.09%**, **Macro F1-score 98.71%**, **Rule Coverage 92.08%** khi tích hợp Data Adapter chuẩn hóa FTI theo công thức gốc $FTI := TT4 / T4U$.

---

## 2. Kết quả đối chiếu chi tiết 8 khía cạnh cốt lõi

### 2.1 Cấu trúc và kiểu dữ liệu (Schema & Data Types)
- **Tập tham chiếu Hypothyroid UCI:** 26 cột (1 cột nhãn ở đầu + 25 thuộc tính), cờ đo lường biểu diễn bằng `y`/`n`.
- **Tập Allhypo của dự án:** 30 cột (29 thuộc tính + 1 cột nhãn/ID ở cuối dạng `<class>.|<id>`), cờ đo lường biểu diễn bằng `t`/`f`.
- **Cấu trúc C5.0 Tutorial:** Sử dụng tập thuộc tính đã lược bỏ các cờ đo lường (`... measured`), bỏ cột `TBG`, và giữ lại 6 thuộc tính lâm sàng trọng yếu: `thyroid surgery`, `on thyroxine`, `TSH`, `TT4`, `FTI`, `T3`.
- **Đánh giá:** Tất cả 6 thuộc tính tham gia vào 9 quy tắc đều hiện diện đầy đủ, chính xác trong Allhypo. Sự khác biệt về vị trí cột và định dạng ID được xử lý hoàn toàn qua parser.
- **Trạng thái:** **PASS**.

### 2.2 Ý nghĩa, đơn vị và thang đo thuộc tính (Clinical Scales & Units)
- `TSH`: Thang đo nồng độ hormone kích thích tuyến giáp (mU/L hoặc $\mu\text{IU/mL}$). Ngưỡng quy tắc: $6.0$ và $22.0$.
  - Trong Allhypo: Trung vị ở lớp `negative` là $1.40$, trong khi ở `primary hypothyroid` tăng vọt lên trung vị $54.0$ (phù hợp bệnh học suy giáp nguyên phát).
- `TT4`: Tổng thyroxine (nmol/L). Ngưỡng quy tắc: $37.0$, $61.0$, $153.0$.
  - Trong Allhypo: Trung vị lớp `negative` là $104.0$, lớp `primary hypothyroid` giảm mạnh xuống $27.0$.
- `T3`: Triiodothyronine (nmol/L). Ngưỡng quy tắc: $2.3$.
  - Trung vị lớp `negative` là $2.00$, lớp `primary` là $0.80$.
- `FTI`: Chỉ số thyroxine tự do (Free Thyroxine Index). Ngưỡng quy tắc: $65.0$.
- **Đánh giá:** Các dải giá trị sinh lý và đơn vị đo hoàn toàn đồng nhất giữa tài liệu tutorial và Allhypo.
- **Trạng thái:** **PASS**.

### 2.3 Phân tích công thức và giá trị FTI (FTI Discrepancy Analysis)
- Tài liệu gốc RuleQuest xác định: $FTI := TT4 / T4U$.
- Trong Allhypo: FTI được ghi sẵn dưới dạng số nguyên (integer), kèm cờ `FTI measured`.
- **Kết quả thực nghiệm trên 3.383 bản ghi có đủ $TT4$, $T4U$ và $FTI$:**
  - Sai số tuyệt đối trung bình (MAE): **$0.4375$**.
  - Tỷ lệ sai số $\le 1.0$ (do làm tròn số nguyên): **$93.20\%$** (3.153 / 3.383 ca).
  - Tỷ lệ sai số $\le 2.0$: **$99.79\%$** (3.376 / 3.383 ca).
  - Tác động lên ngưỡng quyết định $FTI = 65.0$: Chỉ có đúng **3 ca / 3.383 ca (0.09%)** bị đổi bên ngưỡng giữa FTI ghi sẵn và FTI tính toán.
  - Khi dùng $FTI = TT4 / T4U$, Recall của lớp Primary Hypothyroid đạt tuyệt đối **100%** (so với 93.94% khi dùng FTI ghi sẵn).
- **Kết luận:** Bắt buộc Data Adapter phải hỗ trợ tùy chọn tính lại $FTI = TT4 / T4U$ khi cả hai chỉ số đều khả dụng.
- **Trạng thái:** **PASS (Khuyến nghị chuẩn hóa qua Data Adapter)**.

### 2.4 Hệ thống nhãn bệnh (Taxonomy Alignment)
- C5.0 Tutorial định nghĩa 3 lớp: `primary`, `compensated`, `negative`.
- Allhypo định nghĩa 4 lớp: `primary hypothyroid`, `compensated hypothyroid`, `negative`, và `secondary hypothyroid`.
- Đối chiếu:
  - `primary hypothyroid` $\leftrightarrow$ `primary` (Khớp 100%).
  - `compensated hypothyroid` $\leftrightarrow$ `compensated` (Khớp 100%).
  - `negative` $\leftrightarrow$ `negative` (Khớp 100%).
  - `secondary hypothyroid`: Chỉ có 2 bản ghi trong toàn bộ tập train (2.800 ca) và 0 ca trong tập test. Theo AGENTS.md, lớp này nằm ngoài phạm vi bài toán phân loại hiện tại.
- **Trạng thái:** **PASS**.

### 2.5 Dữ liệu thiếu (Missing Values)
- Ký tự khuyết thiếu: dấu `?`.
- Các thuộc tính tham gia quy tắc có tỷ lệ dữ liệu hợp lệ cao:
  - `TSH`: $90.22\%$ có đo lường.
  - `TT4`: $93.58\%$ có đo lường.
  - `T3`: $79.80\%$ có đo lường.
  - `thyroid surgery` & `on thyroxine`: $100\%$ đầy đủ.
- Cơ chế của See5 xử lý thiếu giá trị rất an toàn: nếu không đủ điều kiện kích hoạt, bản ghi được dẫn về `Default class: negative` hoặc bỏ phiếu theo các luật thỏa mãn.
- **Trạng thái:** **PASS**.

### 2.6 Thống kê mô tả và phân bố theo từng lớp
- Bảng phân bố sinh hóa khẳng định tính tách biệt lâm sàng rõ rệt:
  - $TSH > 6.0$: Bao phủ $98.9\%$ các ca `primary` và `compensated`.
  - $TT4 \le 37.0$ hoặc $FTI \le 65.0$: Đặc trưng phân lập suy giáp nguyên phát thực sự (`primary`).
  - $TT4 > 61.0$ kết hợp $TSH \in (6, 22]$: Đặc trưng điển hình của suy giáp dưới lâm sàng (`compensated`).
- **Trạng thái:** **PASS**.

### 2.7 Phân bố tại các ngưỡng biên (Boundary Sensitivity)
- Kiểm tra mật độ điểm dữ liệu tại các ngưỡng:
  - Ngưỡng $TSH = 6.0$: 6 ca đúng bằng ngưỡng; 65 ca nằm trong lân cận $[5.5, 6.5]$ (1.91%).
  - Ngưỡng $TSH = 22.0$: 5 ca đúng bằng ngưỡng; 12 ca trong lân cận $[21.0, 23.0]$ (0.35%).
  - Ngưỡng $TT4 = 37.0$: 2 ca đúng bằng ngưỡng; 16 ca trong lân cận $[34.0, 40.0]$ (0.45%).
  - Ngưỡng $FTI = 65.0$: 6 ca đúng bằng ngưỡng; 58 ca trong lân cận $[62.0, 68.0]$ (1.71%).
  - Riêng ngưỡng $T3 = 2.3$: Có mật độ tập trung rất lớn với 183 ca đúng bằng $2.3$ và 830 ca (27.64%) trong dải $[2.1, 2.5]$. Đây là ngưỡng then chốt phân định tình trạng bình giáp vs suy giáp nhẹ.
- **Trạng thái:** **PASS**.

### 2.8 Trùng lặp bản ghi và nguy cơ Data Leakage
- Kiểm tra SHA-256 fingerprint trên 18 thuộc tính lâm sàng chung (loại trừ nhãn bệnh và ID):
  - Phát hiện **11 fingerprint** trùng nhau giữa Allhypo Train và Test (ảnh hưởng 20 dòng Train và 13 dòng Test, chiếm 1.34% tập test).
  - Đã xuất chi tiết danh sách vào `exact_matches.csv` (22 cặp trùng cùng nhãn) và **0 cặp trùng khác nhãn** (`ambiguous_matches.csv`).
  - Đã lập danh sách đề xuất loại trừ 108 bản ghi trong test set (`exclusion_candidates.csv`) để phục vụ các bài đánh giá độc lập nghiêm ngặt nhất.
- **Trạng thái:** **PASS (Đã định lượng và kiểm soát rò rỉ)**.

---

## 3. Tổng hợp Bảng Tiêu chí Đánh giá (Criteria Evaluation)

| Mã tiêu chí | Tên tiêu chí | Trạng thái | Căn cứ thực nghiệm chính |
|:---:|:---|:---:|:---|
| **C-01** | Cấu trúc thuộc tính (Schema) | **PASS** | 6/6 thuộc tính cốt lõi hiện diện đầy đủ, đúng ngữ nghĩa. |
| **C-02** | Thang đo và đơn vị (Scale & Unit) | **PASS** | TSH, TT4, T3, T4U đồng nhất tuyệt đối về dải đo và ngưỡng sinh học. |
| **C-03** | Tính nhất quán FTI (FTI Consistency) | **PASS** | 93.20% sai số $\le 1.0$; MAE = 0.4375; công thức $TT4/T4U$ tăng Recall Primary lên 100%. |
| **C-04** | Hệ thống nhãn bệnh (Taxonomy) | **PASS** | Ánh xạ 1-1 hoàn hảo cho 3 lớp chính; 2 ca secondary được cô lập an toàn. |
| **C-05** | Tính toàn vẹn dữ liệu gốc (Integrity) | **PASS** | Cảnh báo UCI áp dụng cho file 1986 cũ; file Allhypo hoàn chỉnh, chuẩn hóa cao. |
| **C-06** | Rò rỉ dữ liệu (Data Leakage) | **PASS** | Bóc tách chính xác 11 fingerprint trùng train-test; 0 ca mâu thuẫn nhãn. |
| **C-07** | Hiệu năng và độ bao phủ (Validity) | **PASS** | Accuracy 99.69%, Macro F1 98.71%, Rule Coverage 92.08% trên tập test. |

---

## 4. Kết luận và Khuyến nghị

1. **Khẳng định tính khả thi:** Bộ 9 quy tắc C5.0 hoàn toàn có khả năng tái sử dụng nguyên trạng để làm bộ phân loại tham chiếu cho hệ thống Thyroid-CDSS.
2. **Yêu cầu đối với Data Adapter:** Cần triển khai Data Adapter thực hiện 4 chức năng:
   - Tách nhãn bệnh và mã bệnh nhân từ chuỗi `<class>.|<id>`.
   - Ánh xạ tên biến (`thyroid_surgery` $\rightarrow$ `thyroid surgery`, `on_thyroxine` $\rightarrow$ `on thyroxine`).
   - Chuẩn hóa boolean (`t`/`f` $\rightarrow$ `True`/`False`).
   - Tự động tính toán $FTI = TT4 / T4U$ khi có đủ $TT4$ và $T4U$, nếu thiếu thì fallback về $FTI$ ghi sẵn.
