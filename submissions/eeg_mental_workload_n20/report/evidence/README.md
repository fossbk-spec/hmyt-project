# N20 · Kiểm tra kết quả EEG

Các kết quả ở đây dùng để đối chiếu độc lập. Giữ nguyên các bảng đã nộp trong KT2.

## Chạy lại

Từ thư mục này, dùng môi trường Python 3.12 riêng và lưu kết quả cũ trước khi chạy vì check_stew.py ghi lại CSV tại đây.

```bash
python -m pip install -r requirements.txt
python check_stew.py "/path/to/02_features_all_epochs.csv" > run.txt
python check_pilot.py "/path/to/private_edf_directory" > pilot_run.txt
```

Không đưa thư mục đầu vào hoặc EDF gốc lên GitHub.

## STEW

- Đầu vào là bảng đặc trưng 6.198 cửa sổ của 48 người. Đây là kiểm tra từ đặc trưng, chưa chạy lại toàn bộ từ EEG gốc.
- scores.csv ghi ROC-AUC gộp trên dự đoán ngoài tập huấn luyện, 0,8870 với GroupKFold 8 phần và 0,8974 với LOSO. KT2 ghi 0,888 cho GroupKFold. Giữ riêng hai lần chạy vì chưa xác định nguyên nhân chênh lệch.
- folds.csv và subjects.csv dùng để kiểm tra cách chia người và độ phân tán. ci.csv ghi khoảng tin cậy. paired_delta.csv so sánh từng cấu hình với mô hình 84 biến trên cùng người. Khoảng 95% của chênh lệch khi thêm tỷ số bao gồm 0, chưa đủ bằng chứng cho thấy AUC thay đổi.

## Thử nghiệm lái xe kết hợp N-back

Sáu tệp của một người được xếp theo giờ máy ghi. Trước khi chạy cần đối chiếu SHA-256 với danh sách riêng trong Add-on 01. Script công khai kiểm tra sáu tệp khác nhau. Nhãn 0–2–2–0–0–2 dựa trên lịch dự kiến. Chưa có log xác nhận thời điểm bắt đầu game. Marker không dùng để suy nhãn.

Đối chiếu pilot_run.txt với 63 marker toàn bản ghi, 47 marker trong đoạn từ giây 60 đến trước giây 170. Khoảng ngắt ở trial 1 nằm sau đoạn này. Loại 1 cửa sổ ở trial 4, giữ 323/324 cửa sổ. AUC trung bình ba fold là 0,9516 với cặp trial kiểm tra (1,2), (4,3), (5,6). Chỉ đánh giá các lượt khác nhau của cùng một người. Không dùng số này để kết luận về người mới.
