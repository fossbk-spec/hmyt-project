# Đối chiếu tài liệu tham khảo (11/11 mục `[1]–[11]` = 10 bài báo y văn PDF + 1 trang web tham khảo WHO) — Nhóm N02 (`roi_loan_nhip_tim`)

Danh mục đối chiếu **đủ 11/11 tài liệu tham khảo (`[1]–[11]`)** khớp 1–1 giữa báo cáo cuối (`N02_Final_Report.pdf`) và `report/references.bib`:
- **`[2]–[11]` (10/10 bài báo y văn khoa học):** Có đầy đủ **10 tệp PDF** trong thư mục `references/` và **10/10 DOI** đã xác minh qua Crossref.
- **`[1]` (`who2025cvd` — WHO Fact Sheet):** Không phải bài báo y văn khoa học (nên không lưu file PDF bài báo trong `references/`), mà là **trang web tham khảo trực tuyến chính thức của Tổ chức Y tế Thế giới (WHO)** dùng cho số liệu dịch tễ mở đầu (Mục I) và đã khai báo đầy đủ bằng mục `@misc{who2025cvd}` kèm URL trong `report/references.bib` → **đủ 11/11 đối chiếu tài liệu tham khảo**.

| STT trong báo cáo | Loại tài liệu | Citekey (`.bib`) | Tác giả / Nguồn & Năm | DOI / URL xác minh | Tệp PDF trong `references/` |
|:---:|---|---|---|---|---|
| `[1]` | Trang web tham khảo *(không phải y văn)* | `who2025cvd` | World Health Organization (WHO), 2025 | `https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)` | *Không áp dụng — trang web tham khảo trực tuyến của WHO (đã khai báo `@misc{who2025cvd}` trong `references.bib`)* |
| `[2]` | Bài báo y văn | `wagner2020ptbxl` | Wagner et al., *Scientific Data*, 2020 | `10.1038/s41597-020-0495-6` | `2020_PTB-XL, a large publicly available electrocardiography dataset.pdf` |
| `[3]` | Bài báo y văn | `strodthoff2021deep` | Strodthoff et al., *IEEE JBHI*, 2021 | `10.1109/JBHI.2020.3022989` | `2021_Deep Learning for ECG Analysis Benchmarks and Insights from PTB-XL.pdf` |
| `[4]` | Bài báo y văn | `duranay2026mmgradcam` | Duranay et al., *Scientific Reports*, 2026 | `10.1038/s41598-026-38654-w` | `2026_MM-GradCAM an improved multimodal GradCAM method with 1D and 2D ECG data for detection of cardiac arrhythmia.pdf` |
| `[5]` | Bài báo y văn | `diagnostics16172781` | Tassaddiq et al., *Diagnostics*, 2026 | `10.3390/diagnostics16172781` | `2026_AI-Assisted Multilabel Diagnosis of 12-Lead Electrocardiograms Using an Interpretable Stacked Deep Learning Model with External Validation.pdf` |
| `[6]` | Bài báo y văn | `e23091121` | Śmigiel et al., *Entropy*, 2021 | `10.3390/e23091121` | `2021_ECG Signal Classification Using Deep Learning Techniques Based on the PTB-XL Dataset.pdf` |
| `[7]` | Bài báo y văn | `yoo2021klabelsets` | Yoo et al., *Applied Sciences*, 2021 | `10.3390/app11167758` | `2021_k-Labelsets Method for Multi-Label ECG Signal Classification Based on SE-ResNet.pdf` |
| `[8]` | Bài báo y văn | `narotamo2024deep` | Narotamo et al., *BSPC*, 2024 | `10.1016/j.bspc.2024.106141` | `2024_Deep learning for ECG classification. A comparative study of 1D and 2D representations and multimodal fusion approaches.pdf` |
| `[9]` | Bài báo y văn | `alshaheen2025hybrid` | Al-Shaheen, *JQCSM*, 2025 | `10.29304/jqcsm.2025.17.32506` | `2025_A Hybrid Deep Learning Model Framework for Multi-Label ECG Classification.pdf` |
| `[10]` | Bài báo y văn | `hong2026ecg` | Hong et al., *ANEC*, 2026 | `10.1111/anec.70228` | `2026_Electrocardiogram Abnormality Classification From Summary Statistics With Patient-Level Validation and Process-Focused Evaluation.pdf` |
| `[11]` | Bài báo y văn | `chicco2020machine` | Chicco & Jurman, *BMC Med. Inform. Decis. Mak.*, 2020 | `10.1186/s12911-020-1023-5` | `2020_Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone.pdf` |

> **Ghi chú:** Bài `Zeng et al., 2026` đã được gỡ hoàn toàn khỏi `.bib` và ma trận y văn. Mục `[3]` Strodthoff đã được thống nhất theo bản tạp chí **IEEE JBHI 2021** (`doi: 10.1109/JBHI.2020.3022989`) trên cả báo cáo `.docx/.pdf` lẫn `.bib`.
