# Nhật ký xác minh trích dẫn

Ngày kiểm tra: 24/12/2026. Cách làm: tìm tên bài trên web, đối chiếu DOI với tên bài hiển thị ở trang nhà xuất bản, PubMed/PMC, kho lưu trữ của trường hoặc trang thư mục. Chưa đối chiếu tự động qua Crossref; có thể chạy thêm:

```
python scripts/review_project.py submissions/amd_nhom13 --online
```

## Đã khớp tên bài và DOI

| Citekey | DOI | Nơi đối chiếu |
|---|---|---|
| `yoo2019possibility` | 10.1007/s11517-018-1915-z | Springer |
| `najman2026lirot` | 10.1088/3049-477X/ae81b9 | Trang của nhóm tác giả (AIMLab, Technion) |
| `sobahi2026tpaconvnext` | 10.3390/bioengineering13070781 | MDPI, PubMed |
| `abraham2026augmentation` | 10.1177/20552076261461391 | SAGE, CiteDrive |
| `fathee2026advancing` | 10.3390/vision10020028 | Kho lưu trữ FSM University |
| `zhu2026performance` | 10.2196/97174 | JMIR |
| `agarwal2026automatic` | 10.1038/s41598-026-35428-2 | Nature, PubMed |
| `shi2025enhancing` | 10.1038/s41598-025-01496-z | Danh mục DOAJ |
| `wan2024hcspnet` | 10.32604/cmc.2024.048307 | Tech Science Press |
| `abdelkhalek2024concentrated` | 10.1038/s41598-024-52131-2 | Nature, PMC |
| `he2016deep` | 10.1109/CVPR.2016.90 | Bản PDF của IEEE |
| `woo2018cbam` | 10.1007/978-3-030-01234-2_1 | Springer |
| `lin2017focal` | 10.1109/ICCV.2017.324 | ML Anthology |
| `selvaraju2019gradcam` | 10.1007/s11263-019-01228-7 | arXiv (mục Related DOI) |
| `collins2024tripodai` | 10.1136/bmj-2023-078378 | BMJ, Đại học Oxford |
| `moons2025probastai` | 10.1136/bmj-2024-082505 | Đại học Oxford |
| `grassmann2018deep` | 10.1016/j.ophtha.2018.02.037 | Helmholtz Munich, Đại học Aberdeen |
| `peng2019deepseenet` | 10.1016/j.ophtha.2018.11.015 | PubMed |
| `bhuiyan2020artificial` | 10.1167/tvst.9.2.25 | PMC |
| `hsu2026deep` | 10.1016/j.jfma.2024.12.008 | Thư viện BVB |
| `luo2026performance` | 10.3390/diagnostics16040633 | MDPI |
| `mathieu2024deepalienornet` | 10.1111/aos.16660 | Khớp tên bài, tạp chí, số trang; DOI lấy từ slide của nhóm, **chưa thấy hiển thị ở nguồn đối chiếu** |

`li2021odir` được đối chiếu theo mã arXiv 2102.07978; chưa ghi DOI của bản Springer vì chưa xác minh.

## Thay đổi so với báo cáo v2

1. **Tài liệu [1]** của bản v2 (*Deep Learning-Based Age-Related Macular Degeneration Detection Using Combined OCT and Fundus Images, 2026*) không tìm thấy trên web. Mô hình và số liệu trong Bảng 2.1 khớp với nghiên cứu của Yoo và cộng sự (2019). Bản v3 thay bằng bài này và dùng số liệu trong phần tóm tắt: ảnh đáy mắt AUC 0,914, accuracy 83,5%; kết hợp OCT AUC 0,969, accuracy 90,5%.
2. **Tài liệu [4]**: precision 96% cho AMD, AUC 0,9800 (95% CI 0,9678–0,9895) đã khớp với trang bài báo. Bản v2 ghi thêm ResNet-50, VGG-16, DenseNet nhưng phần tóm tắt chỉ nêu EfficientNet-B0; bảng mới chỉ giữ EfficientNet-B0.
3. **Tài liệu [5]** (Fathee và cộng sự): bản v2 mô tả là ảnh đáy mắt điều kiện thực tế. Toàn văn cho biết dữ liệu là 1.783 ảnh **chụp mạch huỳnh quang** của 163 người; bảng mới đã sửa.
4. Bảng 2.1 mở rộng từ 5 lên 14 công trình, thêm cột dữ liệu, XAI và hạn chế. Bảng đầy đủ kèm mức đọc: `report/ma_tran_y_van.md`.
5. **Tài liệu [17]** (Abd El-Khalek và cộng sự): chưa mở được toàn văn; Accuracy 96,85% khớp với hồ sơ đề tài của môn học (`rubric/topics/amd.json`), các cột còn lại cần nhóm bổ sung.
6. Thêm trích dẫn cho ResNet, CBAM, Focal Loss, Grad-CAM, TRIPOD+AI và PROBAST+AI.

## Tài liệu trên slide

Bảng khảo sát y văn dạng ảnh ở slide 3 cũ được thay bằng bảng rút gọn của ma trận trên, để slide thống nhất với báo cáo. Trang tham khảo của slide liệt kê các bài trong bảng.
