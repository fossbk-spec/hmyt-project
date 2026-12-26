# Kế hoạch quản lý dữ liệu (DMP) — Nhóm n16, phân loại LDL-C

## 1. Loại dữ liệu
- Dữ liệu thứ cấp, dạng bảng: NHANES 2021–2023, 10 file `DEMO_L, BMX_L, TRIGLY_L, TCHOL_L, HDL_L, SMQ_L, PAQ_L, SLQ_L, BPXO_L, BIOPRO_L` (`.xpt`).
- Dữ liệu dẫn xuất: 3.115 người × 62 đặc trưng, nhãn `ldlc_level` (0–4) từ `LBDLDL`.
- Đầu ra: bảng `.csv`, hình `.png`, báo cáo.

## 2. Công cụ và mã nguồn
Python 3.12+, `requirements.txt`, mã trong `src/`, một lệnh `bash run_all.sh`, seed 42.

## 3. Tiêu chuẩn
Giữ tên biến NHANES, đơn vị mg/dL và mmHg, ngưỡng NCEP ATP III; báo cáo theo TRIPOD+AI, PROBAST+AI. Từ điển: `data/data_dictionary.md` (cần sinh và commit).

## 4. Lưu trữ, chia sẻ, thời hạn
- Dữ liệu thô: `data/raw/`, không commit; nguồn chính là CDC; kiểm bằng `data/CHECKSUMS.txt`.
- Mã và kết quả tổng hợp: GitHub `ngocmai300706-a11y/hymt-project`.
- Đề xuất: giữ repo và bản sao làm việc đến 12 tháng sau khi có điểm, sau đó xóa dữ liệu thô trên Colab/Drive; gắn tag bản nộp.

## 5. Riêng tư và đạo đức
Dữ liệu công khai đã khử định danh; chỉ dùng `SEQN` để ghép; không tái định danh; tuân theo điều khoản sử dụng dữ liệu của NCHS; không đưa dữ liệu hạn chế vào công cụ AI.

## 6. Giám sát thực thi (đề xuất phân công)
- 202414851: checksum, từ điển dữ liệu, truy vết làm sạch.
- 202414823: phiên bản mã, môi trường, đối chiếu số trong báo cáo với output.
