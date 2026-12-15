# Nhóm 12 ET4248: Phân loại glaucoma và phân tích vCDR trên REFUGE

**Đề tài đăng ký:** [2.3 — Tự động đo tỷ lệ Cup-to-Disc trên ảnh đáy mắt](https://fossbk-spec.github.io/hmyt-book/du_an/glocom).
**Thực nghiệm báo cáo:** Phân loại glaucoma bằng ConvNeXt-Tiny + ResNet-RS50 trên ảnh màu REFUGE. vCDR được mô tả riêng từ mask tham chiếu; không là đầu vào của mạng. Nhóm không tuyên bố đã đánh giá mô hình phân đoạn OD/OC hoặc hệ thống tự động đo vCDR. Hội đồng có thể đối chiếu sự khác biệt này khi chấm rubric.

| Tài liệu | Liên kết |
|---|---|
| Báo cáo IEEE (Word) | [Bản cuối dùng trên GitHub](report/ET4248_N12_REFUGE_IEEE_Final.docx) |
| Tóm tắt báo cáo | [Phương pháp, kết quả và giới hạn](report/bao_cao_final.md) |
| Phụ lục báo cáo | [TRIPOD+AI, FAIR và PROBAST+AI](report/TRIPOD_AI_FAIR_PROBAST_AI.docx) |
| Thuyết trình | [Bản PDF 60 slide theo mẫu HUST](slides/N12_REFUGE_HUST.pdf) |
| Poster | [PDF khổ A3](slides/N12_REFUGE_Poster_A3.pdf) |
| Mã nguồn | [Notebook huấn luyện](src/refuge_hybrid_training.ipynb), [mã kiểm tra OOF](src/evaluate_refuge.py), [kết quả tổng hợp](src/verified_metrics_summary.json) |
| Dữ liệu | [Cách truy cập REFUGE và giới hạn chia tập](data/README.md) |
| Tài liệu tham khảo | [Danh mục 40 nguồn và link bài](references/README.md), [BibTeX](report/references.bib) |
| Khai báo AI | [Nhật ký hỗ trợ AI](docs/ai_disclosure_log.md) |

## Kết quả chính

Đánh giá nội bộ trên 800 ảnh có nhãn (80 dương tính), dùng 5 fold phân tầng theo nhãn và nguồn ảnh ở **mức ảnh**. Pooled OOF ROC-AUC **0,9489** (95% CI **0,910–0,980**); AP **0,8678**. Mean AUC theo fold **0,9369 ± 0,0510** (SD). Tại ngưỡng Youden chọn trên chính OOF: độ nhạy **88,75%**, độ đặc hiệu **96,94%**, precision **76,34%**, F1 **82,08%**, accuracy **96,13%**; TP/FN/FP/TN = **71/9/22/698**. Baseline tỷ lệ lớp (cùng fold) có ROC-AUC **0,5000**.

Không xem các chỉ số này là test độc lập: 400 ảnh challenge test không có nhãn để tính điểm trong hồ sơ; chưa xác minh tách theo bệnh nhân/mắt. Không có hiệu chỉnh xác suất, Grad-CAM hoặc ablation từng backbone. Không sử dụng kết quả để chẩn đoán.

## Kiểm tra số liệu

Từ thư mục nhóm, tạo môi trường Python rồi chạy:
```sh
python -m pip install -r src/requirements.txt
python src/evaluate_refuge.py /path/to/authorized_oof_predictions.csv --out aggregate_metrics.json
```
CSV phải là bản OOF gốc đúng thứ tự, có cột ImgName, split, Label và oof_prob; không đưa CSV đó lên GitHub. Script kiểm tra lại số liệu phân loại và baseline từ dự đoán lưu, không tái huấn luyện. Notebook huấn luyện ghi cấu hình gốc; cần ảnh/crop và manifest được phép sử dụng để chạy. Với bản công khai, không phát hành ảnh, mask, checkpoint, dữ liệu từng ảnh hay họ tên đầy đủ của thành viên.
