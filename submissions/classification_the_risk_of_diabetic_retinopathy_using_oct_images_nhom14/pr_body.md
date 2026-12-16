## Thông tin bài nộp

- Thư mục: `submissions/classification_the_risk_of_diabetic_retinopathy_using_oct_images_nhom14/`
- Đề tài: 2.2 — Phân loại nguy cơ bệnh võng mạc đái tháo đường từ ảnh SLO/OCT: tái lập có kiểm soát, đánh giá công bằng trên Harvard-FairVision và kiểm toán nhiễu trên OLIVES
- Mốc nộp: Chung kết (M4) — `"milestone": "m4"` trong `submission.json`
- Repo nhóm (nhánh gd1–gd7, nếu có): <điền link nếu có, hoặc ghi "không có">

Nhóm 14 (MSSV 202414858, 202414861, 202414864). PR này cập nhật bài đã nộp theo nhận xét của giảng viên:
- `submission.json`: `group_code` = `nhom14`, thêm `"milestone": "m4"`, `topic_slug` viết thường khớp tên thư mục; bỏ danh sách `artifacts` trỏ tới file không tồn tại.
- Thêm `report/kiem_tra_lan_2.md`, `report/review_paper.xlsx`, `report/bang_so_sanh_y_van.md`, `data/link_tai_du_lieu.txt`, `report/references.bib` (36 mục theo danh mục tài liệu của báo cáo), `report/do_an_dr_slo_oct_nhom14.docx` (báo cáo đầy đủ), `report/phu_luc_fair_tripod_probast.md`, `requirements.txt`, thư mục `results/` (bảng so sánh chi tiết TB ± SD với baseline và bài gốc) (+ `src/Code/04_verify_results.py`).
- Cập nhật README (cấu trúc thư mục, lệnh chạy, hạn chế đã biết).

## Tự kiểm tra trước khi nộp

- [x] `python scripts/validate_submission.py submissions/classification_the_risk_of_diabetic_retinopathy_using_oct_images_nhom14` → `[PASSED]`
- [x] `python scripts/review_project.py submissions/classification_the_risk_of_diabetic_retinopathy_using_oct_images_nhom14 --milestone m4` → đã đọc báo cáo; các mục ❌/⚠️ còn lại giải trình bên dưới (chi tiết trong `report/kiem_tra_lan_2.md`)

## Biomedical Reproducibility Checklist

- [x] Dữ liệu công khai/được cấp phép; ghi rõ nguồn, phiên bản, link tải; không có dữ liệu bệnh nhân thật/định danh
- [ ] Chia tập ở mức bệnh nhân, có `assert` chứng minh Train ∩ Test = ∅ — chia theo bệnh nhân (FairVision: tách chính thức theo đối tượng; OLIVES: 5-fold theo bệnh nhân) nhưng **chưa có `assert` trong mã nộp**
- [x] Scaler / Imputer / chọn đặc trưng / SMOTE chỉ fit trên Train — chuẩn hóa min–max theo từng ảnh (không có thống kê fit toàn tập); ngưỡng Youden và Platt scaling chỉ học trên validation
- [x] Cố định random seed (seed 0–4 với SLO, 0–2 với OCT 3D)
- [ ] `requirements.txt` cố định phiên bản; README có lệnh tái lập kết quả — README có lệnh; **phiên bản thư viện chưa được ghi lại lúc chạy** nên `requirements.txt` chưa cố định
- [ ] Báo cáo Sensitivity, Specificity, F1, ROC-AUC, PR-AUC (+ 95% CI) — có Se, Sp, ROC-AUC, AP, CI 95%; **không báo cáo F1**
- [ ] Có XAI (SHAP/Grad-CAM) và phân tích lỗi sai — **chưa có Grad-CAM**; có phân tích lỗi theo nhóm/ngưỡng (báo cáo Mục 4.6.3), chưa phân tích từng ảnh sai
- [x] Mọi số liệu trong báo cáo truy vết được tới output — `results/` ghi số bảng nguồn; `src/Code/` tính lại số SLO từ `results_*.zip` (lưu trên Drive của nhóm); lưu ý `results/` được chép từ báo cáo, không phải đầu ra máy sinh
- [ ] Mọi trích dẫn có trong `.bib` với DOI đã xác minh — `references.bib` có đủ 36 mục theo báo cáo nhưng **chưa xác minh DOI**; tài liệu [4], [10] báo cáo tự đánh dấu cần đối chiếu
- [ ] Có mục AI Disclosure trong báo cáo + `docs/ai_disclosure_log.md` — <nhóm điền trung thực: đã bổ sung chưa>

## Giải trình (nếu có)

- **Mã huấn luyện:** mã nền `oct_dr_pipeline_v7/proj/*.py` (ViT-B, r3d_18 + FIS, ResNet-18 OLIVES) nằm trong dataset/notebook Kaggle của nhóm và **chưa có trong PR này**; `src/Code/` hiện có mã vá, chạy lại SLO, phân tích thống kê và vẽ hình. <cập nhật khi đã đưa mã nền vào repo>
- Cảnh báo `topic_slug` không có trong `rubric/topics/` là do đề tài 2.2 chưa có file mã hóa rubric riêng; `topic_id` 2.2 đã được giảng viên xác nhận.
- `M4.XAI` còn ❌ và là đúng: đồ án chưa có Grad-CAM. Các ô XAI trong bảng y văn để nhóm điền sau khi đọc bài gốc.
