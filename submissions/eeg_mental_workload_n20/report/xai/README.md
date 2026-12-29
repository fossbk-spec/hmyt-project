# Giải thích dự đoán tải nhận thức trên STEW

![Bảy cửa sổ STEW](shap_cases.png)

## Cách kiểm tra

Đặt xai/ cạnh evidence/ trong report/. Chạy từ report/ với Python 3.12 và bảng đặc trưng STEW của nhóm. Script ghi lại hai tệp kết quả trong xai/.

```bash
python -m pip install -r evidence/requirements.txt matplotlib==3.10.8
python xai/check_xai.py "/path/to/02_features_all_epochs.csv"
```

Mỗi người chỉ xuất hiện ở một fold kiểm tra trong evidence/folds.csv. Với từng fold, fit StandardScaler và Logistic Regression trên những người còn lại. AUC gộp ngoài tập huấn luyện là 0,887016 trên 6.198 cửa sổ. Đây là lần đối chiếu từ CSV, KT2 báo cáo 0,888.

SHAP can thiệp cho mô hình tuyến tính được tính trực tiếp trên thang log-odds. Với đặc trưng chuẩn hóa z, đóng góp thứ j bằng hệ số hồi quy nhân với chênh lệch giữa z_j và trung bình z_j trên tập huấn luyện. Điểm nền là điểm mô hình tại vector trung bình đó. Sai số cộng lại lớn nhất trên 6.198 dòng là 1,49 × 10⁻¹⁴. Dùng ngưỡng điểm 0, không diễn giải điểm thành xác suất nguy cơ.

Trong từng nhóm kết quả, chọn các cửa sổ gần trung vị điểm nhất, bỏ qua người đã chọn. Bảy người khác nhau, mỗi người một cửa sổ. Dòng CSV tính cả tiêu đề. Hình chỉ vẽ 5 đóng góp có trị tuyệt đối lớn nhất. shap_cases.csv lưu toàn bộ 84 đóng góp.

## Đọc từng ca

| Ca | Dòng | Diễn giải |
|---|---:|---|
| TP1 | 2246 | Theta tuyệt đối tại AF4 và F8 kéo điểm xuống. Tổng các thành phần còn lại vẫn đủ đẩy điểm lên +3,20. |
| TP2 | 2353 | Theta tuyệt đối vùng đỉnh phải P8 góp −1,70, trong khi theta tương đối F8 góp +1,51. Điểm cuối +3,20. |
| TP3 | 3278 | Beta chẩm trái O1 góp +2,21, gần bù với alpha trán phải F8 góp −2,11. Tổng điểm +3,20. |
| FP4 | 4704 | Alpha F8 và beta đỉnh trái P7 cùng đẩy về High dù nhãn là nghỉ. Điểm +1,31. |
| FP5 | 3584 | Theta AF4 và F7 cùng kéo về Low nhưng các biến khác lấn át, dẫn tới báo nhầm High ở +1,31. |
| FN6 | 4377 | Alpha F8 góp −3,44, mạnh hơn đóng góp +1,45 của theta F7. Điểm −1,20 nên bỏ sót High. |
| FN7 | 803 | Alpha F8 và theta trán trung tâm FC6 cùng kéo về Low. Điểm −1,19 dù đang làm nhiệm vụ. |

F8 có đóng góp trái dấu giữa FP4 và FN6–7. Dấu SHAP phụ thuộc cả giá trị so với nền lẫn hệ số học được. Không thể suy ra tăng hay giảm công suất chỉ từ dấu đó. Hoạt động mắt có thể ảnh hưởng các kênh phía trước. Khác biệt giữa nghỉ và SIMKAP có thể phản ánh cả yêu cầu thị giác và vận động. Các biến công suất tuyệt đối và tương đối phụ thuộc nhau nên đóng góp từng biến cần đọc cùng các biến khác. Vị trí điện cực không định vị nguồn phát. Các ví dụ này không chứng minh quan hệ nhân quả và không dùng để ước tính tỷ lệ lỗi.
