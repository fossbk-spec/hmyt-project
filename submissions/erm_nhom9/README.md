1. Mục tiêu#Mục tiêuCách thực hiện1Tiền xử lý ảnh y khoa đúng chuẩnChuẩn hóa kích thước $384 \times 384$, chuẩn hóa Z-score ImageNet, biến đổi hình học ngẫu nhiên và Mixup ($\alpha = 1.0$)2Chống rò rỉ dữ liệuChia tập theo mã bệnh nhân (group-based / patient-level split 75/10/15)3Xử lý mất cân bằng lớpSparsityLoss tích hợp trọng số nghịch đảo CLASS_W = [1.0, 9.1]4Giải thích nội tạiSparseBagNet33 (patch $33 \times 33$, Conv2d(512, 2, kernel_size=1), SAP $48 \times 48$)5Đánh giá toàn diệnROC-AUC, Accuracy, Sensitivity, Specificity, Precision, F1-score, Confusion Matrix, phân tích FP/FN6Trực quan hóa lâm sàngPhóng to (upsample) Class Evidence Map về $384 \times 384$ chồng lên ảnh B-scan gốc   2. Bảng kết quả đánh giá trên tập Test (OCTDL, $N = 314$)Mô hình / Thiết lậpROC-AUCAccuracySensitivity (ERM)Specificity (Normal)TP / TN / FP / FNSparseBagNet33 (Đề xuất)0.983989.49%96.77%88.69%30 / 251 / 32 / 1Bài gốc (Mensah et al., 2025)0.9039 (Tübingen); 0.890 (OCTDL)91.24% (ext. 89.03%)92.19%88.59%—   Ghi chú: Ngưỡng quyết định được tối ưu trên tập Validation theo chỉ số Youden's Index trước khi giữ cố định đánh giá trên tập Test. Chiến lược tối ưu kép đẩy Sensitivity lên 96.77% và giảm số ca bỏ sót (FN) xuống còn 1 ca, đổi lại 32 ca FP để bác sĩ nhãn khoa rà soát thêm.   3. Cấu trúc dự ánPlaintextsubmissions/erm_nhom9/
├── data/
│   ├── OCTDL_labels.csv          # File nhãn (giữ nguyên từ repo)
│   └── README_data.md            # Ghi chú nguồn dữ liệu & quy tắc không commit ảnh thô
├── report/
│   └── report_erm_octdl.tex      # Báo cáo LaTeX hoàn chỉnh (biên dịch trên Overleaf)
├── review paper/
│   ├── .gitkeep                  # Giữ thư mục nếu chưa tải PDF gốc
│   └── references_notes.md       # Danh mục tài liệu tham khảo [1]–[18]
├── slide/
│   └── outline_slide.md          # Dàn ý slide thuyết trình & bảng số liệu
├── src/
│   ├── train_sparse_bagnet.py    # Huấn luyện SparseBagNet33 (SparsityLoss + CLASS_W + Mixup)
│   ├── evaluate_octdl.py         # Quét ngưỡng Youden's Index, ROC-AUC, Confusion Matrix & chỉ số
│   └── heatmap_overlay.py        # Phóng to Class Evidence Map 48x48 -> 384x384 & chồng ảnh B-scan
├── README.md                     # Tài liệu tổng quan dự án
├── requirements.txt              # Danh sách thư viện phụ thuộc
└── submission.json               # Metadata nộp bài
```[cite: 22]
