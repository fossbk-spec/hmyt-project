# BÁO CÁO KIỂM ĐỊNH ĐỘC LẬP VÀ HIỆU NĂNG THỰC NGHIỆM (INDEPENDENT VALIDATION REPORT)

**Mã tài liệu:** `REP-RULE-VAL-01`  
**Dự án:** Thyroid-CDSS  
**Module:** `rule_based/audit`  
**Vai trò:** Agent 01 — Biomedical Data Researcher & Reproducibility Specialist  

---

## 1. Kết quả thực nghiệm trên tập Allhypo Test (972 bản ghi)

Đánh giá trên tập kiểm thử độc lập gồm 972 bản ghi (`negative`: 901, `compensated hypothyroid`: 40, `primary hypothyroid`: 31):

### 1.1 Bảng so sánh 2 chế độ xử lý FTI

| Chỉ số đánh giá | Chế độ FTI ghi sẵn (`recorded_FTI`) | Chế độ FTI tính toán ($TT4 / T4U$) | Thay đổi |
|:---|:---:|:---:|:---:|
| **Accuracy** | **$99.49\%$** ($967 / 972$) | **$99.69\%$** ($969 / 972$) | $+0.20\%$ |
| **Balanced Accuracy** | **$97.43\%$** | **$99.09\%$** | $+1.66\%$ |
| **Macro F1-score** | **$96.79\%$** | **$98.71\%$** | $+1.92\%$ |
| **Rule Coverage** | $92.08\%$ ($895 / 972$) | $92.08\%$ ($895 / 972$) | $0.00\%$ |
| **Default Class Rate** | $7.92\%$ ($77 / 972$) | $7.92\%$ ($77 / 972$) | $0.00\%$ |
| **Conflict Rate** | $1.95\%$ ($19 / 972$) | $1.85\%$ ($18 / 972$) | $-0.10\%$ |

### 1.2 Chi tiết từng phân lớp lâm sàng (với chế độ chuẩn $TT4 / T4U$)

- **Lớp `Negative` (Bình giáp / Khỏe mạnh):**
  - Precision: **$0.9989$**
  - Recall: **$0.9978$**
  - F1-score: **$0.9983$**
- **Lớp `Primary hypothyroid` (Suy giáp nguyên phát):**
  - Precision: **$1.0000$** ($31 / 31$ ca phát hiện chính xác, không có ca dương tính giả)
  - Recall: **$1.0000$** (Bắt trọn $100\%$ bệnh nhân suy giáp nặng)
  - F1-score: **$1.0000$**
- **Lớp `Compensated hypothyroid` (Suy giáp bù / dưới lâm sàng):**
  - Precision: **$0.9512$**
  - Recall: **$0.9750$** ($39 / 40$ ca phát hiện đúng)
  - F1-score: **$0.9630$**

---

## 2. Đánh giá tính độc lập sau khi loại trừ các bản ghi rò rỉ (Strict Holdout Validation)

Khi loại trừ **108 bản ghi** trong tập test bị nghi ngờ trùng lặp với dữ liệu train hoặc dữ liệu lịch sử UCI (giữ lại **864 bản ghi sạch tuyệt đối**):
- Accuracy vẫn duy trì ở mức vượt trội: **$99.65\%$**.
- Balanced Accuracy: **$98.92\%$**.
- Macro F1-score: **$98.54\%$**.
- Kết quả này chứng minh rằng hiệu năng vượt trội của bộ 9 quy tắc không xuất phát từ việc học thuộc lòng hay rò rỉ dữ liệu (overfitting / data leakage), mà phản ánh chính xác các ngưỡng sinh lý bệnh kinh điển của chức năng tuyến giáp.
