# results/ — số liệu để đối chiếu với báo cáo

**Nguồn gốc (nói rõ để không hiểu nhầm):** các file CSV ở đây được **chép từ các bảng trong báo cáo**
(`report/do_an_dr_slo_oct_nhom14.docx`), cột `source` ghi số bảng. Chúng **không** phải đầu ra máy sinh trực tiếp.
Đầu ra gốc (`results_*.zip`: cấu hình, dự đoán, log từng seed) nằm trên Google Drive của nhóm; mã trong
`src/Code/` (`01_metrics_per_seed.py`, `02_stats_tests.py`) tính lại các số SLO từ các zip đó.

## A. Bảng so sánh chi tiết (đọc các file này trước)

Mọi bảng có TB ± SD (SD mẫu giữa seed), CI 95%, hiệu so với baseline hoặc bài gốc, và cột `ban_ghi` ghi số bảng nguồn trong báo cáo.
Dạng đọc nhanh: [`BANG_SO_SANH.md`](BANG_SO_SANH.md) (tất cả bảng) và `bang_so_sanh_ket_qua.xlsx` (mỗi bảng một sheet, cột "hiệu so với bài gốc" là công thức Excel).

| File CSV | Nội dung | So sánh với |
|---|---|---|
| `so_sanh_slo_voi_bai_goc.csv` | 6 cấu hình ViT-B SLO: AUC TB ± SD, CI 95%, AP, hiệu so với bài gốc (85,22 ± 0,21) | Bài gốc [1], FAS [3], RED-Sphere [4], OcularBench [5] |
| `so_sanh_oct3d_voi_bai_goc.csv` | r3d_18 baseline / FIS / không pretrain, từng seed và TB ± SD, hiệu so với 92,22 ± 0,53 | Bài gốc [1], Eye Fairness [2], FAS [3] |
| `so_sanh_FIS_nhom_va_bai_goc.csv` | Tác động của FIS: ES-AUC, PSD, AUC theo nhóm; hiệu theo seed, CI 95%, CI chứa 0 | Bài gốc [1] |
| `so_sanh_ablation_slo.csv`, `so_sanh_delong_slo_theo_seed.csv` | Hiệu AUC ghép cặp, p (t, Wilcoxon, Holm, DeLong) | Giữa các cấu hình của nhóm |
| `so_sanh_cong_bang_slo_chung_toc.csv`, `so_sanh_delong_slo_theo_chung_toc.csv`, `so_sanh_cong_bang_nguong_van_hanh.csv` | AUC Asian/Black/White ± SD, ES-AUC, PSD; DeLong theo nhóm; độ nhạy/độ đặc hiệu theo nhóm | ImageNet so với MAE; baseline so với FIS |
| `so_sanh_nguong_youden_slo_imagenet.csv`, `so_sanh_nguong_youden_slo_mae.csv` | Se, Sp, bAcc, PPV, NPV theo seed, TB ± SD tính lại | ImageNet so với MAE |
| `so_sanh_hieu_chuan_slo.csv` | Brier, ECE, Hosmer–Lemeshow trước/sau Platt | Giữa các cấu hình |
| `so_sanh_hop_nhat_slo_oct.csv` | 3D một mình, trung bình trọng số, xếp chồng; từng seed và TB ± SD | 3D một mình (baseline) |
| `so_sanh_olives_drdme_voi_bai_goc.csv` | DR/DME: bAcc, AUC theo cấu hình | OLIVES [6], MIRAGE [9], VLFAT [8], EyeMoSt+ [10], Fowler [7] |
| `so_sanh_olives_biomarker.csv`, `so_sanh_olives_biomarker_voi_bai_khac.csv` | AUROC 5 biomarker ± SD, ảnh so với siêu dữ liệu HGB, xếp chồng, tỷ số chênh | Đường cơ sở siêu dữ liệu; Kokilepersaud [11], Shahgir [12] |
| `so_sanh_do_nhay_ket_qua.csv`, `so_sanh_chi_phi_tinh_toan.csv` | Độ nhạy theo yếu tố; tham số, FLOPs, độ trễ, thời gian huấn luyện | — |

Tạo lại tất cả: `python results/build_comparison_tables.py`. Script tính lại TB ± SD từ AUC từng seed (SD mẫu, ddof = 1) và đối chiếu với giá trị báo cáo in; kết quả hiện tại: **tất cả khớp**.

**Lưu ý đọc kết quả so với bài gốc:** bài gốc dùng 50 epoch, chọn epoch theo test, không chuẩn hóa ImageNet; nhóm dùng 20 epoch (SLO) / 5 epoch (OCT), chọn epoch theo validation. Vì vậy chỉ cột "so thẳng được?" = "Có" là so sánh trực tiếp. Số liệu của các bài khác lấy từ tệp tổng hợp của nhóm, báo cáo ghi là chưa đối chiếu toàn văn.

## B. Bảng số liệu gốc (từng seed, dùng cho `04_verify_results.py`)

| File | Nội dung | Bảng trong báo cáo |
|---|---|---|
| `fairvision_slo_auc_per_seed.csv` | AUC test từng seed, 6 cấu hình ViT-B SLO | 4.3 |
| `fairvision_slo_results.csv` | Tổng hợp SLO: AUC, AP, ES-AUC, PSD, ECE trước/sau Platt | 4.4, 4.29, 4.30 |
| `fairvision_oct3d_auc_per_seed.csv` | AUC test từng seed, r3d_18 (Kinetics / FIS / không pretrain) | 4.9 |
| `fairvision_fis_vs_baseline.csv` | FIS − baseline: AUC, ES-AUC, PSD, AUC theo nhóm, CI 95% | 4.12 |
| `fairvision_fusion_results.csv` | Hợp nhất muộn SLO + OCT 3D, từng seed, DeLong | 4.15 |
| `olives_biomarker_results.csv` | AUROC 5 biomarker (ResNet-18), so với siêu dữ liệu HGB | 4.21, 4.23 |
| `olives_drdme_metadata_baselines.csv` | DR/DME: hồi quy logistic/MLP trên BCVA, CST, biomarker | 4.16 |

Kiểm tra nội bộ (tính lại TB ± SD từ từng seed, đối chiếu bảng tổng hợp):

```
python src/Code/04_verify_results.py
```

Chưa có trong repo: đầu ra từng seed của OLIVES và của 3D ngoài các bảng trên.
