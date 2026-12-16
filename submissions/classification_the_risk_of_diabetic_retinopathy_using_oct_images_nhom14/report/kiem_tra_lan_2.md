# Biên bản kiểm tra lần 2 — Nhóm 14, đề tài 2.2, mốc Chung kết (M4)

- Đề tài: Phân loại nguy cơ bệnh võng mạc đái tháo đường từ ảnh SLO/OCT (Harvard-FairVision, OLIVES)
- Thành viên (MSSV): 202414858, 202414861, 202414864
- Ngày kiểm tra: 2026-12-08
- Công cụ: `scripts/validate_submission.py`; `scripts/review_project.py` v1.0.0 (`--milestone m4`, chạy offline, chưa dùng `--online`)

Biên bản này ghi kết quả chạy công cụ trên thư mục nộp sau khi sửa theo nhận xét của giảng viên, và những việc nhóm **chưa** làm được. Đây không phải điểm.

## 1. Việc đã sửa theo nhận xét

| Nhận xét | Đã làm | Kiểm chứng |
|---|---|---|
| `submission.json`: `group_code` sai, thiếu `milestone` | `group_code` = `nhom14`; thêm `"milestone": "m4"`; `topic_id` giữ `2.2`; `topic_slug` viết thường để khớp tên thư mục; bỏ danh sách `artifacts` trỏ tới file không tồn tại | `validate_submission.py` → `[PASSED]`; `review_project.py` không còn cảnh báo tên thư mục ≠ `<topic_slug>_<group_code>` |
| Thân PR là mẫu trắng | Điền thư mục, đề tài, mốc, kết quả validator, checklist trung thực, giải trình | `--pr-body`: 6/12 mục checklist đã đánh dấu (các mục còn lại là hạn chế thật, xem mục 3) |
| Thiếu file kiểm tra lần 2 | File này | — |
| Thiếu `requirements.txt` | Thêm; **chưa cố định phiên bản** (xem mục 3) | `F.REQUIREMENTS` |
| Thiếu `.bib` | `report/references.bib`: 36 mục theo đúng danh mục [1]–[36] của báo cáo | `review_project.py` đọc được 36 mục .bib |
| Thiếu file kết quả | `results/` (7 CSV + README) và `src/Code/04_verify_results.py` | Script tính lại TB ± SD từ từng seed: tất cả khớp bảng tổng hợp |
| `report/` chỉ có bài IEEE | Thêm báo cáo đầy đủ `report/do_an_dr_slo_oct_nhom14.docx` | Công cụ nay đọc 2 tài liệu báo cáo |
| README | Cập nhật cấu trúc thư mục, lệnh chạy, hạn chế; sửa đường dẫn viết hoa cũ và SD của xếp chồng baseline (0,27 → 0,25 theo tính lại từ Bảng 4.15) | — |

## 2. Kết quả `review_project.py` (m4)

✅ 16 · ⚠️ 10 · ❌ 2 · 👤 3 · ➖ 5; không có vấn đề nghiêm trọng (rò rỉ, dữ liệu định danh, sao chép cao).

Còn ❌:
- `M1.LIT_MATRIX` — công cụ không nhận ra bảng so sánh y văn. Báo cáo có bảng đối chiếu các bài liên quan ở Chương 2; nhóm coi đây có thể là dương tính giả và nhờ giảng viên xác nhận.
- `M4.XAI` — **đúng**: đồ án chưa làm Grad-CAM/saliency (báo cáo nêu rõ ở Mục 4.3 và Chương 5).

Còn ⚠️: `S.MANIFEST` (đề tài 2.2 chưa có file trong `rubric/topics/`), `M1.EDA`, `M2.SPLIT_ASSERT`, `M2.PREPROCESS`, `M2.PR`, `M3.PROPOSED`, `M3.REGULARIZATION`, `M3.TRACKING`, `M4.ERROR_ANALYSIS`, `I.CITATION_INTEGRITY`.

## 3. Việc chưa làm được (nêu thẳng)

1. **Mã huấn luyện chưa có trong repo.** Mã nền `oct_dr_pipeline_v7/proj/*.py` (train.py, models.py, ...) và các cell chạy OCT 3D / FIS / OLIVES ResNet-18 nằm trong dataset và notebook Kaggle của nhóm. `src/Code/` mới có mã vá, chạy lại SLO, phân tích thống kê và vẽ hình. Cách lấy mã: `src/Code/README.md`, mục 2.
2. **Phiên bản thư viện chưa được ghi lại** lúc chạy (báo cáo, Chương 3 và 5). `requirements.txt` vì vậy chưa cố định phiên bản; cần thay bằng `pip freeze`/`pip_freeze_full.txt` từ `code_snapshot.zip` khi có.
3. **DOI chưa xác minh**: 35/36 mục `.bib` chưa có `doi`; [4] và [10] báo cáo tự đánh dấu cần đối chiếu với bản gốc. Cần chạy `review_project.py --online`.
4. **Chưa có `assert` Train ∩ Test = ∅** theo mã bệnh nhân trong mã nộp, dù việc chia tập là theo bệnh nhân.
5. **Chưa có Grad-CAM**; phân tích lỗi mới ở mức nhóm/ngưỡng (Mục 4.6.3), chưa ở mức từng ảnh. Không báo cáo F1.
6. **`results/` chép từ báo cáo**, không phải đầu ra máy sinh; đầu ra gốc (`results_*.zip`) nằm trên Drive.
7. **AI Disclosure**: báo cáo chưa có mục tuyên bố sử dụng AI và repo chưa có `docs/ai_disclosure_log.md`.
