# AI and AI-Assisted Technologies Disclosure Log

- **Đề tài:** 1.2 — Phân loại đa nhãn rối loạn nhịp tim từ ECG 12 chuyển đạo (`roi_loan_nhip_tim`)
- **Nhóm thực hiện:** Nhóm N02 (MSSV: `20233789`, `20233778`)
- **Cam kết trách nhiệm:** Nhóm chịu trách nhiệm **100%** về tính chính xác khoa học, mã nguồn, số liệu thực nghiệm và trích dẫn trong toàn bộ đồ án. Không có dữ liệu bệnh nhân thực (PHI/PII) nào được gửi lên các dịch vụ AI trực tuyến.

## Nhật ký sử dụng công cụ AI và quy trình kiểm chứng

| Giai đoạn | Công cụ | Mục đích & Prompt tóm tắt | Kiểm chứng độc lập của nhóm |
|---|---|---|---|
| M1–M2 (EDA & Tiền xử lý) | GitHub Copilot, Google Gemini | Tra cứu định dạng WFDB/SCP-ECG của PTB-XL, gợi ý cấu trúc hàm kiểm toán chống rò rỉ dữ liệu (`assert_patient_disjoint`) và chuẩn hóa Z-score theo từng bản ghi/chuyển đạo. | Chạy trực tiếp trên `data/ptbxl_database.csv` trong `notebooks/1_eda.ipynb` và `notebooks/2_preprocessing.ipynb`; viết unit test `test_patient_split_audit_rejects_overlap` (`pytest src -q` đạt `8/8 passed`). |
| M2–M3 (Baselines, Mô hình đề xuất & Ablation) | Google Antigravity | Thiết kế các cờ bật/tắt `Exact-Parent Ablation` trong `src/models.py` (`use_inception`, `use_bigru`, `use_attention_pool`, `use_clinical`), tích hợp `ResNet1DClassifier`, `TensorBoard SummaryWriter` và Paired Bootstrap + Holm adjustment. | Chạy huấn luyện và đánh giá thật trên GPU RTX 3050; đối chiếu 100% số liệu với `models/checkpoints/baselines_eval_cache.json` và `ablation_results_cache.json`; kiểm tra tương thích checkpoint `inception_bigru_best.pt`. |
| M4 (Đa độ đo, Calibration & XAI) | Google Antigravity | Bổ sung `2.000`-resample Bootstrap 95% CI, Calibration Curve (`ECE`, `Brier`), Fairness Subgroup Analysis, `1D Grad-CAM` cho 6 ca FP/FN, `Lead Occlusion 12×5`, `Temporal Attention` và `Deletion Faithfulness Test`. | Chạy tuần tự toàn bộ 12 cell code của `notebooks/4_xai_and_results_visualization.ipynb`; kiểm chứng lại trực tiếp từ raw WFDB Test Fold 10 (`61,36s`, `Macro AUROC = 0,9011`); đối chiếu báo cáo `report` tiếng Đức/Anh trong PTB-XL cho 6 ca FP/FN. |
| Final (Báo cáo, Trích dẫn & RDM) | Google Gemini, Google Antigravity | Rà soát trích dẫn `.bib`, biên tập cấu trúc Phụ lục FAIR/TRIPOD+AI/PROBAST+AI, tính bổ sung `CITL`, `Calibration Slope`, Cluster Bootstrap (`1.871` BN), `Decision Curve Analysis (Net Benefit)` và soạn thảo `final.md` / `kiem_tra_lan_3.md`. | Chạy `scripts/validate_submission.py` (`[PASSED]`) và `scripts/review_project.py --milestone final --online` xác minh 10/10 DOI qua Crossref; tự mở 3 PDF gốc ngẫu nhiên (`Wagner 2020`, `Strodthoff 2021`, `Al-Shaheen 2025`) đối chiếu trang/bảng. |
