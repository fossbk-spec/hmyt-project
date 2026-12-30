# GlaucoAssist AI — nghiệm thu Windows chính thức

**GO cho demo học thuật offline, không GO cho chẩn đoán lâm sàng.** Bản cuối: `GlaucoAssist_FINAL.html` SHA256 `f155bf87795263863257bfa44074590a7432ad6913ff4b1d895af366c918afed`.

## Phối hợp và phiên bản
- PPTK/HMYT thực sự bàn giao RC1 (SHA256 06b5652ed272b6d4b48ba59e50b825724474ef9ea5e0d48bae82dfa99f7896fd); CRC và hash khớp trên laptop. RC1 sửa khóa vàng, race xuất phiếu/race mask, mask tiếp giáp nền; còn hiển thị tỷ lệ cũ sau ảnh lỗi (Print đã khóa).
- Dot tái hiện lỗi Windows, sửa duy nhất trạng thái tải/lỗi trên bản sao RC1, giữ mọi bảo vệ race. Đã kiểm thử lại bản cuối trên Windows Chrome 159 + Edge (phiên bản chính xác trong FINAL_qa.json).
- Skydive: BLOCKED, không có quyền điều khiển/kênh truy cập trực tiếp được xác nhận; không gán kết quả Dot cho Skydive.
- Bản gốc v3 và RC1 được bảo toàn. F0, checkpoint, v2.4 và BME2 không chỉnh sửa.

## Ma trận nghiệm thu
| Ưu tiên | Chức năng | Kết quả | Bằng chứng |
|---|---|---|---|
| P0 | Mở ảnh RGB, QC tự động | PASS | Chrome/Edge mở file://, ảnh hợp lệ tự đề xuất; 1 ảnh development được phép dùng tại máy. |
| P0 | QC 3 mức và cảnh báo | PASS | Mô phỏng: tốt, vàng (mờ/tương phản thấp), đỏ (đen/trắng/cạnh 200px); không phải tiêu chuẩn lâm sàng. |
| P0 | Ảnh gốc và tăng cường, zoom, kênh lục | PASS | Zoom/kênh lục không đổi vCDR; xem bản tăng cường chỉ để quan sát. |
| P0 | Brightness, contrast, pan | NOT RUN | Các nút có sẵn; chưa kiểm hết thao tác riêng. |
| P0 | Ước tính RGB + viền OD/OC | PASS functional | Ảnh mô phỏng 187/59 px → 0,316; bắt buộc duyệt; không phải phân vùng hoặc ước tính lâm sàng đã xác nhận. |
| P0 | Đo 4 mốc + hoàn tác | PASS | Pointer thật: 138/276 =0,500; hoàn tác → chưa đủ mốc. |
| P0 | Mask tham chiếu | PASS | Native và GTS 200/100=0,500; sai cỡ/thiếu lớp/cup chạm nền bị chặn. |
| P0 | Ảnh lỗi, chuyển nhanh, số/hồ sơ cũ | PASS | JPEG hỏng/MIME sai: ẩn ảnh và ratio, ghi chú trống, khóa đo/in; rapid switch dùng ảnh mới. |
| P0 | Race phiếu và mask | PASS | 0 lần in cũ sau đổi ảnh; mask cũ trễ và hai mask nối tiếp không mở hộp duyệt sai. |
| P0 | A4 PDF | PASS | Chrome/Edge một trang A4 594,96×841,92 pt. Đã render xem trực quan không cắt chữ; red/yellow chưa duyệt không báo số. |
| P0 | Offline và JS | PASS | Mô phỏng/ca lỗi/compare/vault: navigator.onLine=false, 0 HTTP(S) requests, 0 Runtime exceptions. |
| P1 | Hồ sơ, hai mắt, nhiều lần và biểu đồ | PASS | Ba ca giả, hai mắt, cùng mắt hai ngày, SVG trend, ΔvCDR=0,000. |
| P1 | Lưu hồ sơ mật khẩu | PASS | Tải tệp mới, reload, sai mật khẩu bị từ chối; đúng khôi phục đủ ba bản ghi. |
| P1 | Nền sáng/tối | PASS | Đổi và trở lại nền tối trên Edge. |
| P1 | Toàn màn hình | BLOCKED | Headless click không tạo full-screen; cần xác nhận bằng trình duyệt có cửa sổ. Nút không chặn demo. |
| P1 | Tối ưu 1366×768 | PASS | bodyWidth=1351≤1366, screenshot mô phỏng rà trực quan. |
| P1 | Tìm/lọc hồ sơ nâng cao | NOT RUN | Chưa kiểm riêng hành vi bộ lọc/danh sách. |
| Điều kiện | Hybrid F0 / Grad-CAM | BLOCKED by design | F0 chưa đạt parity CPU 1e-5; không nới sai số, không suy luận giả, AI khóa. |
| Khoa học | Độ chính xác lâm sàng | NOT RUN | Không thử trên bệnh nhân, official test, PAPILA; RGB chỉ đề xuất dựa vào tương phản/elip. |

## Hiệu năng quan sát
- Edge mở HTML đến ready 0,404 giây; một fixture development đã được phép load/QC 0,203 giây. Chỉ kiểm khả năng mở và QC, không lưu ảnh hay kết quả cụ thể cá thể.
- Chrome kiểm bổ sung: tiến trình cha riêng working set ~150 MiB (157.261.824 byte), private ~46,8 MiB; CPU tích lũy 2,53 giây; renderer JS heap đang sử dụng ~0,78 MiB. Không phải RSS toàn bộ đa tiến trình hay mức CPU %, không được diễn giải như vậy.
- Toàn bộ phép kiểm tiến hành offline, ảnh/case tổng hợp, trừ một fixture development cục bộ nêu trên. Không GPU/huấn luyện/test/PAPILA.

## Mở và trình diễn
1. Mở `01_Website/GlaucoAssist_FINAL.html` bằng Chrome/Edge. Không cần internet hoặc server.
2. Ảnh mẫu → Chất lượng → Đo vCDR → Ước tính RGB → xem hai viền, chọn đã kiểm tra → dùng bốn mốc.
3. Ghi chú “Ảnh mô phỏng, chỉ trình diễn”; In/Lưu PDF chọn A4.
4. Tab AI khóa: báo cáo OOF F0 96,76% ROC-AUC/91,17% AP là nghiên cứu nội bộ REFUGE, không phải hiệu năng web.
5. Không dùng web để tự chẩn đoán; QC và elip RGB đang thử nghiệm, vCDR không thay khám lâm sàng.

Bằng chứng kỹ thuật: FINAL_qa.json, FINAL_qa_extended_fresh.json, FINAL_qa_extra.json, FINAL_race_QA.json, FINAL_qa_additional.json, PDF/PNG mô phỏng. Bản sao dự phòng v3.1 Dot đã kiểm chức năng nhưng không bao gồm toàn bộ race protection của PPTK, chỉ lưu làm tham chiếu; RC1/v3 gốc HOLD vì số cũ.