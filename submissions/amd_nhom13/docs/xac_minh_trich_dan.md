# Nhật ký xác minh trích dẫn

Ngày kiểm tra: 24/12/2026. Cách làm: tìm tên bài trên web, đối chiếu DOI với tên bài hiển thị ở trang nhà xuất bản, PubMed/PMC, kho lưu trữ của trường hoặc trang thư mục. Chưa đối chiếu tự động qua Crossref; có thể chạy thêm:

```
python scripts/review_project.py submissions/amd_nhom13 --online
```

## Đã khớp tên bài và DOI

| Citekey | DOI | Nơi đối chiếu |
|---|---|---|
| `najman2026lirot` | 10.1088/3049-477X/ae81b9 | Trang của nhóm tác giả (AIMLab, Technion) |
| `sobahi2026tpaconvnext` | 10.3390/bioengineering13070781 | MDPI, PubMed |
| `diseasespecific2026augmentation` | 10.1177/20552076261461391 | CiteDrive (chưa có tên tác giả) |
| `fathee2026advancing` | 10.3390/vision10020028 | Kho lưu trữ FSM University |
| `zhu2026performance` | 10.2196/97174 | JMIR |
| `agarwal2026automatic` | 10.1038/s41598-026-35428-2 | Nature, PubMed |
| `shi2025enhancing` | 10.1038/s41598-025-01496-z | Danh mục DOAJ |
| `wan2024hcspnet` | 10.32604/cmc.2024.048307 | Tech Science Press |
| `abdelkhalek2024concentrated` | 10.1038/s41598-024-52131-2 | Nature, PMC |
| `he2016deep` | 10.1109/CVPR.2016.90 | Bản PDF của IEEE |
| `woo2018cbam` | 10.1007/978-3-030-01234-2_1 | Springer |
| `lin2017focal` | 10.1109/ICCV.2017.324 | ML Anthology |
| `collins2024tripodai` | 10.1136/bmj-2023-078378 | BMJ, Đại học Oxford |
| `moons2025probastai` | 10.1136/bmj-2024-082505 | Đại học Oxford |

`li2021odir` được đối chiếu theo mã arXiv 2102.07978; chưa ghi DOI của bản Springer vì chưa xác minh.

## Cần nhóm xử lý trong báo cáo v2

1. **Tài liệu [1]**, *Deep Learning-Based Age-Related Macular Degeneration Detection Using Combined OCT and Fundus Images, 2026*: **không tìm thấy bài nào có tên này.** Mô hình và số liệu ghi ở Bảng 2.1 (VGG-19 + Random Forest, RBM, DBN, Inception-v3; AUC 0,981 và 0,958) trùng với số liệu mà bài arXiv 2409.00718 dẫn lại từ một nghiên cứu trước. Khả năng cao là bài của Yoo và cộng sự, *The possibility of the combination of OCT and fundus images for improving the diagnostic accuracy of deep learning for age-related macular degeneration: a preliminary experiment* (PubMed 30349958). Nhóm cần mở bài gốc, xác nhận số liệu rồi sửa tên bài, năm và DOI. Mục này chưa được đưa vào `references.bib`.
2. **Tài liệu [4]**, *Disease-specific data augmentation…*: phần tóm tắt nêu mô hình EfficientNet-B0, AUC tăng từ 96,55% lên 97,23%, accuracy từ 85,83% lên 89,58%. Bảng 2.1 lại ghi ResNet-50, VGG-16, DenseNet, precision 96,0% và AUC 0,9800. Nhóm cần đối chiếu với toàn văn.
3. **Grad-CAM**: notebook có dùng, báo cáo cần thêm trích dẫn bài gốc và xác minh DOI.
