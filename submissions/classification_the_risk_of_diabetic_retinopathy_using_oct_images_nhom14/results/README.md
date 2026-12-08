# results/ — số liệu để đối chiếu với báo cáo

**Nguồn gốc (nói rõ để không hiểu nhầm):** các file CSV ở đây được **chép từ các bảng trong báo cáo**
(`report/do_an_dr_slo_oct_nhom14.docx`), cột `source` ghi số bảng. Chúng **không** phải đầu ra máy sinh trực tiếp.
Đầu ra gốc (`results_*.zip`: cấu hình, dự đoán, log từng seed) nằm trên Google Drive của nhóm; mã trong
`src/Code/` (`01_metrics_per_seed.py`, `02_stats_tests.py`) tính lại các số SLO từ các zip đó.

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
