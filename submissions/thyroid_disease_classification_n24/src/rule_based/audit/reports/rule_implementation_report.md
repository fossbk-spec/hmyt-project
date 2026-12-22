# BÁO CÁO ĐẶC TẢ HÌNH THỨC HÓA 9 QUY TẮC C5.0 (RULE IMPLEMENTATION REPORT)

**Mã tài liệu:** `REP-RULE-SPEC-01`  
**Dự án:** Thyroid-CDSS  
**Module:** `rule_based/audit`  
**Vai trò:** Agent 01 — Biomedical Data Researcher & Reproducibility Specialist  

---

## 1. Nguồn gốc và Nguyên bản trích xuất

Bộ quy tắc được trích xuất nguyên văn từ tài liệu chính thức:
- **Tài liệu nguồn:** *See5 / C5.0: An Informal Tutorial* (Ross Quinlan, RuleQuest Research).
- **URL tham chiếu:** `https://www2.cs.uh.edu/~ceick/ai/C5-Tutorial.html#RULESETS`
- **Lệnh thực thi gốc của tác giả:** `c5.0 -f hypothyroid -r`
- **Lớp mặc định (Default class):** `negative`

---

## 2. Bảng đặc tả chi tiết 9 quy tắc

| Mã luật | Nhãn dự đoán | Độ tin cậy (Confidence) | Support / Errors | Lift | Biểu thức điều kiện logic |
|:---:|:---:|:---:|:---:|:---:|:---|
| **Rule 1** | `primary` | $0.970$ | $31 / 0$ | $42.7$ | `thyroid surgery = f` $\land$ `TSH > 6.0` $\land$ `TT4 <= 37.0` |
| **Rule 2** | `primary` | $0.892$ | $63 / 6$ | $39.3$ | `TSH > 6.0` $\land$ `FTI <= 65.0` |
| **Rule 3** | `compensated` | $0.986$ | $141 / 1$ | $17.7$ | `on thyroxine = f` $\land$ `thyroid surgery = f` $\land$ `TSH > 6.0` $\land$ `TT4 <= 153.0` $\land$ `FTI > 65.0` |
| **Rule 4** | `compensated` | $0.784$ | $114 / 24$ | $14.1$ | `thyroid surgery = f` $\land$ `TSH > 6.0` $\land$ `TSH <= 22.0` $\land$ `T3 <= 2.3` $\land$ `TT4 > 61.0` |
| **Rule 5** | `negative` | $0.999$ | $2225 / 2$ | $1.1$ | `TSH <= 6.0` |
| **Rule 6** | `negative` | $0.997$ | $296 / 0$ | $1.1$ | `on thyroxine = t` $\land$ `FTI > 65.0` |
| **Rule 7** | `negative` | $0.996$ | $240 / 0$ | $1.1$ | `TT4 > 153.0` |
| **Rule 8** | `negative` | $0.968$ | $531 / 16$ | $1.1$ | `TSH <= 22.0` $\land$ `T3 > 2.3` $\land$ `TT4 > 61.0` |
| **Rule 9** | `negative` | $0.925$ | $38 / 2$ | $1.0$ | `thyroid surgery = t` |

---

## 3. Cơ chế suy luận (Inference Mechanism)

Bộ quy tắc C5.0 hoạt động như một tập luật không thứ tự (unordered ruleset):
1. **Khớp luật (Rule Matching):** Một bản ghi bệnh nhân được đưa qua toàn bộ 9 quy tắc một cách độc lập.
2. **Bỏ phiếu có trọng số (Weighted Voting):**
   - Mỗi quy tắc được kích hoạt sẽ bỏ một phiếu cho lớp dự đoán của nó, với trọng số phiếu bằng chính **Confidence score** của quy tắc đó.
   - Tổng điểm của từng lớp:
     $$\text{Score}(C) = \sum_{R_i \text{ kích hoạt}, \text{target}(R_i) = C} \text{Confidence}(R_i)$$
3. **Quyết định lớp chiến thắng:**
   - Lớp có tổng điểm phiếu cao nhất sẽ được chọn làm nhãn dự đoán cuối cùng:
     $$\hat{y} = \arg\max_C \text{Score}(C)$$
4. **Xử lý xung đột và Hòa phiếu (Conflict & Tie Breaking):**
   - Nếu xảy ra hòa phiếu giữa các lớp, chọn lớp có quy tắc đơn lẻ đạt confidence cao nhất.
5. **Dự đoán mặc định (Default Class Fallback):**
   - Nếu bản ghi không kích hoạt bất kỳ quy tắc nào trong số 9 quy tắc (ví dụ: các ca thiếu thông tin xét nghiệm TSH), hệ thống tự động gán nhãn dự đoán là `Default class: negative`.
   - Kết quả này được gắn nhãn cờ `is_default = True` để phân biệt với kết quả phân loại dựa trên chứng cứ thực nghiệm.
