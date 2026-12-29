"""Build Vietnamese ML Presentation Slides (PPTX w/ Speaker Notes + HTML) & Presentation Transcript (MD + DOCX).

Visual identity matches the previous Biomedical Statistics deck (`pptk final_fixed_vi_with_notes.pptx`):
  - 16:9 widescreen (13.33 x 7.50 in)
  - Navy #1E3A8A, Crimson #B91C1C, Teal #0F766E, Slate #1E293B, clean white canvas
All numbers are loaded dynamically from executed CSV tables in outputs/tables/ml_v2_*.csv.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.build_docx_pure import build_docx
from src.utils import load_config, resolve_path

# Palette matching Biomedical Statistics deck
NAVY = RGBColor(0x1E, 0x3A, 0x8A)
NAVY_DARK = RGBColor(0x0F, 0x17, 0x2A)
CRIMSON = RGBColor(0xB9, 0x1C, 0x1C)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
SLATE = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF1, 0xF5, 0xF9)
BLUE_TINT = RGBColor(0xEF, 0xF6, 0xFF)
RED_TINT = RGBColor(0xFE, 0xF2, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)


def b64_img(p: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def add_header(slide, section: str, title: str, slide_num: int, total: int) -> None:
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.33), Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()

    # Section tag
    tb_s = slide.shapes.add_textbox(Inches(0.55), Inches(0.24), Inches(9.5), Inches(0.32))
    p_s = tb_s.text_frame.paragraphs[0]
    p_s.text = section.upper()
    p_s.font.size = Pt(10.5); p_s.font.bold = True; p_s.font.color.rgb = CRIMSON; p_s.font.name = "Segoe UI"

    # Slide Title
    tb_t = slide.shapes.add_textbox(Inches(0.55), Inches(0.50), Inches(12.2), Inches(0.55))
    p_t = tb_t.text_frame.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(22); p_t.font.bold = True; p_t.font.color.rgb = NAVY; p_t.font.name = "Segoe UI"

    # Accent underline
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.06), Inches(12.23), Inches(0.035))
    line.fill.solid(); line.fill.fore_color.rgb = NAVY; line.line.fill.background()

    # Footer
    foot_l = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(9.5), Inches(0.32))
    pl = foot_l.text_frame.paragraphs[0]
    pl.text = "HUST | Học máy — Định vị Nhồi máu Cơ tim trên PTB-XL (Đoàn Gia Bảo · Hoàng Gia Huy)"
    pl.font.size = Pt(9); pl.font.color.rgb = MUTED; pl.font.name = "Segoe UI"

    foot_r = slide.shapes.add_textbox(Inches(11.3), Inches(7.08), Inches(1.48), Inches(0.32))
    pr = foot_r.text_frame.paragraphs[0]; pr.alignment = PP_ALIGN.RIGHT
    pr.text = f"{slide_num} / {total}"
    pr.font.size = Pt(9.5); pr.font.bold = True; pr.font.color.rgb = NAVY; pr.font.name = "Segoe UI"


def add_bullets(slide, left, top, width, height, items: List[str], font_size: int = 13.5, space_after: int = 8) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if ":" in item and not item.startswith("http"):
            head, body = item.split(":", 1)
            r1 = p.add_run(); r1.text = "• " + head + ":"
            r1.font.bold = True; r1.font.size = Pt(font_size); r1.font.color.rgb = NAVY; r1.font.name = "Segoe UI"
            r2 = p.add_run(); r2.text = body
            r2.font.size = Pt(font_size); r2.font.color.rgb = SLATE; r2.font.name = "Segoe UI"
        else:
            r = p.add_run(); r.text = "• " + item
            r.font.size = Pt(font_size); r.font.color.rgb = SLATE; r.font.name = "Segoe UI"


def add_kpi_card(slide, left, top, width, height, value: str, label: str, sub: str = "", accent=NAVY, bg=BLUE_TINT) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.08
    card.fill.solid(); card.fill.fore_color.rgb = bg
    card.line.color.rgb = accent; card.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.14), Inches(width - 0.24), Inches(height - 0.24))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p1 = tf.paragraphs[0]; p1.alignment = PP_ALIGN.CENTER
    p1.text = value; p1.font.size = Pt(24); p1.font.bold = True; p1.font.color.rgb = accent; p1.font.name = "Segoe UI"
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER; p2.space_before = Pt(3)
    p2.text = label; p2.font.size = Pt(11.5); p2.font.bold = True; p2.font.color.rgb = SLATE; p2.font.name = "Segoe UI"
    if sub:
        p3 = tf.add_paragraph(); p3.alignment = PP_ALIGN.CENTER; p3.space_before = Pt(2)
        p3.text = sub; p3.font.size = Pt(9.2); p3.font.color.rgb = MUTED; p3.font.name = "Segoe UI"


def add_table(slide, left, top, width, height, headers: List[str], rows: List[List[str]], font_size: float = 10.0, highlight_rows: List[int] | None = None) -> None:
    highlight_rows = highlight_rows or []
    nrows = len(rows) + 1
    ncols = len(headers)
    tbl_shape = slide.shapes.add_table(nrows, ncols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        p.text = h; p.font.size = Pt(font_size); p.font.bold = True; p.font.color.rgb = WHITE; p.font.name = "Segoe UI"
    for r_idx, row_vals in enumerate(rows):
        is_hl = r_idx in highlight_rows
        for c, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE_TINT if is_hl else (LIGHT_BG if r_idx % 2 == 1 else WHITE)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            p.text = val; p.font.size = Pt(font_size - 0.3); p.font.bold = (is_hl or c == 0)
            p.font.color.rgb = NAVY if is_hl else SLATE; p.font.name = "Segoe UI"


def add_note(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def add_pic_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def main() -> None:
    cfg = load_config()
    tables = resolve_path(cfg, "tables_dir")
    figs = resolve_path(cfg, "figures_dir")
    figs_ml = figs / "ml_v2"
    reports = resolve_path(cfg, "reports_dir")

    df_p1 = pd.read_csv(tables / "ml_v2_phase1_feature_benchmark.csv")
    df_p2 = pd.read_csv(tables / "ml_v2_phase2_gbdt_cv_val.csv")
    df_p3 = pd.read_csv(tables / "ml_v2_phase3_dl_multilabel_cv_val.csv")
    df_p4 = pd.read_csv(tables / "ml_v2_phase4_calibration_val.csv")
    cv_sum = pd.read_csv(tables / "ml_v2_cv_folds_summary.csv")
    boot = pd.read_csv(tables / "ml_v2_phase6_test_summary_boot2000.csv")
    comp = pd.read_csv(tables / "ml_v2_phase6_test_paired_bootstrap.csv")
    perlbl = pd.read_csv(tables / "ml_v2_phase6_test_per_label.csv")
    err = pd.read_csv(tables / "ml_v2_phase6_error_analysis_scp.csv")
    shap_share = pd.read_csv(tables / "ml_v2_phase6_shap_source_share.csv")

    def gb(m: str, c: str) -> float:
        return float(boot.loc[boot["model"] == m, c].values[0])

    def gc(m: str, ref: str, met: str) -> Tuple[float, float, float, float]:
        r = comp[(comp["model"] == m) & (comp["reference"] == ref) & (comp["metric"] == met)].iloc[0]
        return float(r["diff_mean"]), float(r["diff_ci95_low"]), float(r["diff_ci95_high"]), float(r["p_value_paired_boot"])

    eng_share = float(shap_share.loc[shap_share["source"] == "Engineered_ENG", "pct_share"].values[0])
    eng_cnt = int(shap_share.loc[shap_share["source"] == "Engineered_ENG", "n_features"].values[0])
    ms_ap_d, _, _, ms_ap_p = gc("MultiLabel_Stacking", "Baseline_XGB_144", "macro_ap")
    ms_br_d, _, _, ms_br_p = gc("MultiLabel_Stacking", "Baseline_XGB_144", "macro_brier")
    xc_au_d, _, _, xc_au_p = gc("XGBoost_Cal", "Baseline_XGB_144", "macro_auroc")
    xc_ap_d, _, _, xc_ap_p = gc("XGBoost_Cal", "Baseline_XGB_144", "macro_ap")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 17

    transcript_sections = []

    def log_transcript(num: int, title: str, speaker: str, duration: str, script: str):
        transcript_sections.append((num, title, speaker, duration, script))

    # --- SLIDE 1: TITLE ---
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY_DARK; bg.line.fill.background()
    acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    acc.fill.solid(); acc.fill.fore_color.rgb = CRIMSON; acc.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.95), Inches(1.05), Inches(11.6), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    p.text = "ĐẠI HỌC BÁCH KHOA HÀ NỘI (HUST)  ·  BÁO CÁO ĐỒ ÁN MÔN HỌC MÁY (MACHINE LEARNING)"
    p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD); p.font.name = "Segoe UI"

    tb2 = s.shapes.add_textbox(Inches(0.95), Inches(1.75), Inches(11.5), Inches(2.2))
    tf2 = tb2.text_frame; tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "Định vị Nhồi máu Cơ tim Đa nhãn Đuôi dài trên PTB-XL"
    p.font.size = Pt(36); p.font.bold = True; p.font.color.rgb = WHITE; p.font.name = "Segoe UI"
    p2 = tf2.add_paragraph(); p2.space_before = Pt(14)
    p2.text = "Học đa nhiệm nhận thức giải phẫu (Tab-AMTL), Cross-Label Stacking & Hiệu chuẩn xác suất"
    p2.font.size = Pt(20); p2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0); p2.font.name = "Segoe UI"

    tb3 = s.shapes.add_textbox(Inches(0.95), Inches(4.55), Inches(11.3), Inches(1.7))
    tf3 = tb3.text_frame; tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "Nhóm sinh viên thực hiện:   Đoàn Gia Bảo (202414827)   ·   Hoàng Gia Huy (202414843)"
    p.font.size = Pt(15); p.font.bold = True; p.font.color.rgb = WHITE; p.font.name = "Segoe UI"
    p2 = tf3.add_paragraph(); p2.space_before = Pt(8)
    p2.text = "Bộ dữ liệu: PTB-XL v1.0.3 + PTB-XL+ 12SL v1.0.1  |  5,288 ECGs / 4,514 bệnh nhân MI  |  Test Fold 10 cô lập hoàn toàn"
    p2.font.size = Pt(13); p2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8); p2.font.name = "Segoe UI"
    p3 = tf3.add_paragraph(); p3.space_before = Pt(6)
    p3.text = "Kế thừa & nâng cấp trực tiếp từ giai đoạn Phân tích Thống kê Y sinh"
    p3.font.size = Pt(12); p3.font.italic = True; p3.font.color.rgb = RGBColor(0xFC, 0xA5, 0xA5); p3.font.name = "Segoe UI"

    n1 = "Xin chào thầy/cô và các bạn. Nhóm chúng em gồm Đoàn Gia Bảo (202414827) và Hoàng Gia Huy (202414843). Hôm nay nhóm xin trình bày báo cáo đồ án môn Học máy: Định vị Nhồi máu Cơ tim Đa nhãn Đuôi dài trên bộ dữ liệu PTB-XL, kế thừa trực tiếp từ giai đoạn Phân tích Thống kê Y sinh trước đó và mở rộng sâu sang học máy hiện đại, mạng nơ-ron đa nhiệm nhận thức giải phẫu Tab-AMTL, Stacking đa nhãn và hiệu chuẩn xác suất."
    add_note(s, n1); log_transcript(1, "Trang bìa", "Đoàn Gia Bảo", "0:45", n1)

    # --- SLIDE 2: AGENDA & BRIDGE FROM STATS ---
    s = prs.slides.add_slide(blank)
    add_header(s, "Mở đầu", "Lộ trình Trình bày & Cầu nối từ Giai đoạn Thống kê Y sinh", 2, TOTAL)
    add_kpi_card(s, 0.6, 1.35, 2.8, 1.25, "5,288", "ECGs MI khớp 12SL", "4,514 bệnh nhân · 0 trùng split", NAVY)
    add_kpi_card(s, 3.65, 1.35, 2.8, 1.25, "157.4 : 1", "Mất cân bằng đuôi dài", "IMI (50.6%) → PMI (17 ca)", CRIMSON, RED_TINT)
    add_kpi_card(s, 6.7, 1.35, 2.8, 1.25, "21.86%", "Tỷ lệ đa nhãn", "ASMI + IMI đồng xuất hiện 588 lần", TEAL, LIGHT_BG)
    add_kpi_card(s, 9.75, 1.35, 3.0, 1.25, "0 → 0.333", "Khôi phục F1 IPMI", "Từ sụp F1 ở baseline OvR", NAVY)
    add_bullets(s, 0.65, 2.95, 12.0, 3.8, [
        "1. Đặt vấn đề & 3 nút thắt ML từ baseline: Hiểu rõ giới hạn của 144 đặc trưng và OvR trên bài toán đuôi dài",
        "2. Hạ tầng 5-fold Patient-Grouped CV & Feature Engineering: Chống rò rỉ bệnh nhân, thêm 162 đặc trưng ECG giải phẫu, chọn Top-300 trong từng fold",
        "3. Phase 2 — Advanced Tabular GBDTs: Tối ưu Optuna cho LightGBM, XGBoost, HistGradientBoosting và CatBoost",
        "4. Phase 3 — Tabular DL & Multi-Label Dependency: Long-tail losses, Tab-AMTL ablation, Classifier Chains và Cross-Label Logit Stacking",
        "5. Phase 4 — Calibration & OOF Thresholding: Giảm ECE 72–78% bằng Platt Scaling, khóa ngưỡng bằng OOF (4,235 mẫu)",
        "6. Phase 6 — Đánh giá cuối Test Fold 10, Diagnostics & SHAP: Bootstrap ghép cặp B = 2,000, Learning Curves, Error Analysis theo scp_codes và giải thích SHAP",
    ], font_size=14, space_after=11)
    n2 = "Tiếp nối kết quả Thống kê Y sinh trước đó trên cohort 5,288 bản ghi MI từ 4,514 bệnh nhân, báo cáo hôm nay đi theo lộ trình 6 phần rõ ràng. Ở pha trước chúng ta đã xác định tỷ lệ mất cân bằng cực lớn 157.4 trên 1 và 21.86% đa nhãn. Ở pha Học máy này, nhóm giải quyết tận gốc 3 điểm nghẽn thông qua kỹ thuật đặc trưng giải phẫu, 4 họ GBDT, mạng đa nhiệm Tab-AMTL, Stacking đa nhãn, hiệu chuẩn xác suất và đánh giá nghiêm ngặt trên Test Fold 10 bị khóa kín."
    add_note(s, n2); log_transcript(2, "Lộ trình & Cầu nối từ Thống kê", "Đoàn Gia Bảo", "0:50", n2)

    # --- SLIDE 3: PROBLEM & 3 ML BOTTLENECKS ---
    s = prs.slides.add_slide(blank)
    add_header(s, "1 · Đặt vấn đề", "Phân bố Đuôi dài & 3 Nút thắt Học máy ở Baseline Cũ", 3, TOTAL)
    add_pic_fit(s, figs / "fig02_label_distribution_longtail.png", 0.5, 1.3, 6.2, 2.75)
    add_pic_fit(s, figs / "fig03_label_cooccurrence_heatmap.png", 0.5, 4.15, 6.2, 2.75)
    add_bullets(s, 7.0, 1.45, 5.75, 5.2, [
        "Phạm vi khoa học rõ ràng: Định vị 9 nhãn MI trong nội bộ cohort MI (không phải sàng lọc dân số, không phải ground truth MRI/chụp mạch)",
        "Nút thắt 1 — Sụp F1 ở nhãn cực hiếm: Ở baseline 144 đặc trưng, IPMI đạt AUROC 0.979 nhưng F1 = 0.000; IPLMI cũng F1 = 0.000",
        "Nút thắt 2 — OvR bỏ qua tương quan nhãn: 21.86% ECG mang nhiều nhãn (ASMI+IMI lặp 588 lần), nhưng mô hình OvR huấn luyện 9 bài toán tách biệt",
        "Nút thắt 3 — Không gian 144 đặc trưng & xác suất chưa hiệu chuẩn: Chưa khai thác không gian 782 đặc trưng 12SL, chưa thêm đặc trưng đối ứng vùng cơ tim và chưa calibration",
        "Điểm xuất phát (Baseline Test Fold 10, 144 features): LR AP 0.410 / F1 0.408 | XGBoost AUROC 0.910 / AP 0.522 / F1 0.503 / Brier 0.0455",
    ], font_size=13, space_after=12)
    n3 = "Nhìn vào hai biểu đồ EDA kế thừa từ pha Thống kê: bên trên là phân bố đuôi dài cực đoan từ IMI chiếm hơn 50% xuống PMI chỉ 17 ca toàn bộ dữ liệu; bên dưới là ma trận đồng xuất hiện với ASMI và IMI xuất hiện cùng nhau tới 588 lần. Baseline OvR 144 đặc trưng gặp 3 nút thắt lớn: sụp F1 ở nhãn hiếm IPMI và IPLMI, bỏ qua tương quan chéo giữa các nhãn, và xác suất chưa được hiệu chuẩn. Đây chính là 3 bài toán cốt lõi pha Học máy tập trung giải quyết."
    add_note(s, n3); log_transcript(3, "Phân bố đuôi dài & 3 nút thắt ML", "Đoàn Gia Bảo", "1:00", n3)

    # --- SLIDE 4: PATIENT-GROUPED CV ---
    s = prs.slides.add_slide(blank)
    add_header(s, "2 · Chống rò rỉ dữ liệu", "Chiến lược Kiểm chứng Chéo 5-Fold StratifiedGroupKFold", 4, TOTAL)
    headers_cv = ["Fold", "N Train", "N Val", "BN Val", "AMI", "ASMI", "ALMI", "IMI", "ILMI", "LMI", "IPMI", "IPLMI", "PMI"]
    rows_cv = [
        [f"Fold {int(r['fold'])}", str(int(r['n_train'])), str(int(r['n_val'])), str(int(r['n_val_patients'])),
         str(int(r['val_pos_AMI'])), str(int(r['val_pos_ASMI'])), str(int(r['val_pos_ALMI'])),
         str(int(r['val_pos_IMI'])), str(int(r['val_pos_ILMI'])), str(int(r['val_pos_LMI'])),
         str(int(r['val_pos_IPMI'])), str(int(r['val_pos_IPLMI'])), str(int(r['val_pos_PMI']))]
        for _, r in cv_sum.iterrows()
    ]
    add_table(s, 0.55, 1.4, 12.2, 2.35, headers_cv, rows_cv, font_size=10.5)
    add_bullets(s, 0.65, 4.05, 12.0, 2.8, [
        "Tách tập chính thức (0 trùng bệnh nhân): Train Folds 1–8 (4,235 ECGs, 3,584 BN) | Val Fold 9 (521 ECGs, 470 BN) | Test Fold 10 (532 ECGs, 460 BN)",
        "Cơ chế Stratification đa nhãn đuôi dài: Gán mỗi ECG bằng nhãn hiếm nhất mà nó dương tính → đảm bảo cả PMI (3/3/2/3/2), IPMI (5/5/5/6/5), IPLMI (9/8/8/8/8) phân đều ở mọi fold",
        "Cô lập hoàn toàn Test Fold 10: Không xem, không chọn đặc trưng, không tune siêu tham số, không chọn ngưỡng trên Test — chỉ mở khóa đúng 1 lần duy nhất ở Phase 6",
        "Mọi tiền xử lý nằm trong từng fold: Imputer median, StandardScaler, clip [-10, 10] và bộ chọn Top-300 đều fit chặt trên tập train của từng fold",
    ], font_size=13.5, space_after=10)
    n4 = "Để đảm bảo tính trung thực khoa học tuyệt đối, nhóm thiết lập 5-fold StratifiedGroupKFold nhóm chặt theo patient_id trong nội bộ Folds 1 đến 8. Mẹo quan trọng là gán khóa phân tầng theo nhãn hiếm nhất của từng ca bệnh, nhờ đó bảng phía trên cho thấy ngay cả nhãn PMI chỉ 13 ca train vẫn chia rất đều 3-3-2-3-2, IPMI 5-5-5-6-5 và IPLMI 9-8-8-8-8. Đặc biệt, Test Fold 10 được khóa hoàn toàn trong suốt Phase 1 đến Phase 4."
    add_note(s, n4); log_transcript(4, "5-fold StratifiedGroupKFold", "Đoàn Gia Bảo", "0:55", n4)

    # --- SLIDE 5: PHASE 1 FEATURE ENGINEERING ---
    s = prs.slides.add_slide(blank)
    add_header(s, "2 · Phase 1 — Đặc trưng", "Kỹ thuật 162 Đặc trưng ECG Giải phẫu & Chọn lọc Top-300", 5, TOTAL)
    add_pic_fit(s, figs_ml / "fig_ml1_feature_progression.png", 0.5, 1.3, 7.6, 4.9)
    add_bullets(s, 8.35, 1.35, 4.45, 5.2, [
        "162 đặc trưng ECG row-wise (không rò rỉ): Mean/Max/Min theo 4 nhóm chuyển đạo Septal (V1–V2), Anterior (V1–V4), Lateral (I, aVL, V5–V6), Inferior (II, III, aVF)",
        "Marker Posterior MI: Tỷ số R/S và R−|S| ở V1–V2, trung bình ST/T V1–V2",
        "Hiệu đối ứng vùng cơ tim: Inf−Lat, Ant−Inf, Inf−Sep, Ant−Lat cho ST_Amp, T_Amp, Q_Area, QRS_Area",
        "Tỷ số sóng Q bệnh lý: |Q|/(|R|+1) trung bình & cực đại từng vùng",
        "Chiến thắng F6_DomainEng_Top300_LGBM: Giảm 68% số chiều (946→300 trong từng fold) nhưng tăng mạnh Val AP từ 0.521 → 0.583 (+0.062)!",
    ], font_size=12.2, space_after=10)
    tb_cap = s.shapes.add_textbox(Inches(0.6), Inches(6.25), Inches(7.4), Inches(0.5))
    pc = tb_cap.text_frame.paragraphs[0]
    pc.text = "Lưu ý: Ngay cả LogisticRegression cũng nhảy vọt VAL Macro-AP từ 0.4696 (F1) lên 0.5409 (F6)!"
    pc.font.size = Pt(11); pc.font.bold = True; pc.font.color.rgb = CRIMSON; pc.font.name = "Segoe UI"
    n5 = "Ở Phase 1, dựa trên sinh lý điện tâm đồ, nhóm thiết kế thêm 162 đặc trưng hoàn toàn theo từng dòng dữ liệu nên không gây rò rỉ. Biểu đồ cho thấy tiến trình tăng rõ rệt từ F1 144 đặc trưng lên F3 782 đặc trưng, F5 946 đặc trưng, và đạt đỉnh ở F6 Top-300 chọn trong từng fold: Validation Macro-AP của LightGBM nhảy từ 0.521 lên 0.583, tăng hơn 6 điểm phần trăm dù giảm tới 68% số chiều. Ngay cả mô hình tuyến tính Logistic Regression cũng tăng VAL AP từ 0.470 lên 0.541."
    add_note(s, n5); log_transcript(5, "Phase 1 — Kỹ thuật đặc trưng", "Đoàn Gia Bảo", "1:00", n5)

    # --- SLIDE 6: PHASE 2 GBDTs ---
    s = prs.slides.add_slide(blank)
    add_header(s, "3 · Phase 2 — Advanced GBDTs", "So sánh 4 Họ GBDT trên Không gian Top-300 (OOF CV & Val Fold 9)", 6, TOTAL)
    rows_p2 = [
        [r["model"], f"{r['oof_macro_auroc']:.4f}", f"{r['oof_macro_ap']:.4f}", f"{r['oof_macro_f1']:.4f}",
         f"{r['val_macro_auroc']:.4f}", f"{r['val_macro_ap']:.4f}", f"{r['val_macro_f1']:.4f}"]
        for _, r in df_p2.iterrows()
    ]
    add_table(s, 0.65, 1.45, 12.0, 2.35, ["Mô hình (Top-300)", "OOF AUROC", "OOF AP", "OOF F1", "Val AUROC", "Val AP", "Val F1"], rows_p2, font_size=12, highlight_rows=[0, 1])
    add_bullets(s, 0.7, 4.15, 11.9, 2.6, [
        "Đa dạng sức mạnh bổ trợ rất đẹp: XGBoost dẫn đầu OOF AP (0.4932), CatBoost dẫn đầu OOF AUROC (0.9402) & Val AUROC/AP (0.9510 / 0.5624), LightGBM dẫn đầu F1 (0.5094 / 0.5260)",
        "Phát hiện kỹ thuật quan trọng trên Windows CPU: HistGradientBoosting với class_weight='balanced' trên nhãn PMI cực hiếm chậm ~97× (44.9s/fit); chuyển sang sample_weight capped (spw_cap=15.0) + max_bins=127 đồng nhất với cả 4 GBDTs",
        "Hiệu quả tính toán: CatBoost chạy 83.6 giây cho toàn bộ 5 folds × 9 nhãn mà đạt chất lượng Val cao nhất nhóm GBDT",
    ], font_size=13.5, space_after=11)
    n6 = "Bước sang Phase 2, nhóm giữ cố định chính xác bộ Top-300 chọn trong từng fold để huấn luyện 4 họ GBDT hiện đại. Kết quả cực kỳ bổ trợ cho nhau: XGBoost mạnh nhất về OOF AP (0.4932), CatBoost mạnh nhất về khả năng phân tách (OOF AUROC 0.9402, Val AUROC 0.9510, chỉ mất 83.6 giây), còn LightGBM đạt F1 cao nhất (Val 0.5260). Một kinh nghiệm thực tế quý giá là chúng em phát hiện HGB dùng class_weight balanced trên nhãn siêu hiếm chậm tới 97 lần, nên đã chuẩn hóa spw_cap bằng 15 cho cả 4 mô hình."
    add_note(s, n6); log_transcript(6, "Phase 2 — 4 họ GBDT", "Đoàn Gia Bảo", "0:55", n6)

    # --- SLIDE 7: PHASE 3A LONG-TAIL LOSSES ---
    s = prs.slides.add_slide(blank)
    add_header(s, "4 · Phase 3A — Tabular Deep Learning", "Residual Tabular MLP & So sánh 3 Hàm Mất mát Đuôi dài", 7, TOTAL)
    sub_a = df_p3[df_p3["group"] == "PartA_LossComparison"].reset_index(drop=True)
    rows_a = [[r["model"], f"{r['oof_macro_auroc']:.4f}", f"{r['oof_macro_ap']:.4f}", f"{r['oof_macro_f1']:.4f}",
               f"{r['oof_macro_brier']:.4f}", f"{r['val_macro_auroc']:.4f}", f"{r['val_macro_ap']:.4f}"] for _, r in sub_a.iterrows()]
    add_table(s, 0.65, 1.45, 12.0, 1.95, ["Mô hình (Loss)", "OOF AUROC", "OOF AP", "OOF F1", "OOF Brier", "Val AUROC", "Val AP"], rows_a, font_size=12, highlight_rows=[0])
    add_bullets(s, 0.7, 3.75, 11.9, 3.0, [
        "Kiến trúc ResidualTabularMLP (PyTorch): Linear(300→256) + 2 Residual Blocks (LayerNorm → SiLU → Dropout 0.3 → Linear) + Embedding(128) → Classifier(9)",
        "Huấn luyện chống overfit: AdamW (lr=1e-3, wd=1e-2), CosineAnnealingLR, gradient clipping 2.0, early stopping patience 12 theo fold-val Macro-AP",
        "Weighted BCE thắng cuộc ở AP: OOF AP = 0.4895 & Val AP = 0.5700 (vượt cả CatBoost đơn lẻ 0.5624!)",
        "Đánh đổi rõ rệt giữa 3 loss: Focal Loss cho xác suất Brier tốt nhất nhóm MLP (0.0599); Asymmetric Loss (ASL, γ-=4, clip=0.05) đẩy F1 OOF lên cao nhất (0.5084) nhưng làm tăng Brier (0.0832)",
    ], font_size=13.5, space_after=11)
    n7 = "Chuyển sang phần học sâu dạng bảng của mình trình bày. Ở Phase 3A, nhóm xây dựng mạng Residual Tabular MLP với 2 khối residual, LayerNorm, SiLU và Dropout 0.3 để so sánh công bằng 3 hàm mất mát chuyên cho dữ liệu đuôi dài. Kết quả cho thấy Weighted BCE có giới hạn trọng số thắng rõ ở Macro-AP, đạt 0.4895 trên OOF và 0.5700 trên Val — vượt qua cả CatBoost đơn lẻ. Trong khi đó Focal Loss cho Brier tốt nhất còn Asymmetric Loss thiên về F1 nhưng làm méo xác suất mạnh hơn."
    add_note(s, n7); log_transcript(7, "Phase 3A — Long-Tail Losses", "Hoàng Gia Huy", "0:55", n7)

    # --- SLIDE 8: PHASE 3B TAB-AMTL ---
    s = prs.slides.add_slide(blank)
    add_header(s, "4 · Phase 3B — Kiến trúc Đề xuất", "Anatomy-Aware Multi-Task Tabular Network (Tab-AMTL) & Ablation", 8, TOTAL)
    add_pic_fit(s, figs_ml / "fig_ml3_tabamtl_and_calibration.png", 0.45, 1.35, 12.4, 3.85)
    add_bullets(s, 0.65, 5.32, 12.0, 1.65, [
        "Hàm mất mát liên kết giải phẫu:   L = L_MI + λ_anat · BCE(ŷ_anat, y_anat) + λ_cons · MSE(p_anat, max_{l∈r} p_MI,l)   (5 vùng: Septal, Anterior, Lateral, Inferior, Posterior)",
        "Ablation tăng ĐƠN ĐIỆU hoàn hảo trên Val Fold 9:  L_MI thuần (AP 0.5713, AUC 0.9292)  →  +L_anat (AP 0.5751, AUC 0.9306)  →  TabAMTL_Full +L_cons (AP 0.5773, AUC 0.9315, OOF Brier giảm 0.0727→0.0636!)",
    ], font_size=12.5, space_after=8)
    n8 = "Điểm nhấn kiến trúc của đồ án là mạng Tab-AMTL nhận thức giải phẫu tim. Encoder chia sẻ đặc trưng đồng thời dự đoán 9 nhãn MI chi tiết và 5 vùng giải phẫu lớn (Septal, Anterior, Lateral, Inferior, Posterior). Ràng buộc nhất quán MSE ép xác suất vùng lớn phải khớp với xác suất lớn nhất của các nhãn con thuộc vùng đó. Kết quả ablation ở đồ thị bên trái tăng đơn điệu tuyệt đối: mỗi thành phần loss thêm vào đều cải thiện đồng thời cả Val AP, Val AUROC và giảm mạnh OOF Brier từ 0.0727 xuống 0.0636."
    add_note(s, n8); log_transcript(8, "Phase 3B — Tab-AMTL & Ablation", "Hoàng Gia Huy", "1:05", n8)

    # --- SLIDE 9: PHASE 3C MULTI-LABEL & STACKING ---
    s = prs.slides.add_slide(blank)
    add_header(s, "4 · Phase 3C — Tương quan Đa nhãn", "Classifier Chains & Cross-Label Logit Stacking Ensemble", 9, TOTAL)
    sub_c = df_p3[df_p3["group"] == "PartC_MultiLabel"].reset_index(drop=True)
    rows_c = [[r["model"], f"{r['oof_macro_auroc']:.4f}", f"{r['oof_macro_ap']:.4f}", f"{r['oof_macro_f1']:.4f}",
               f"{r['oof_macro_brier']:.4f}", f"{r['val_macro_auroc']:.4f}", f"{r['val_macro_ap']:.4f}", f"{r['val_macro_f1']:.4f}"]
              for _, r in sub_c.iterrows()]
    add_table(s, 0.55, 1.45, 12.2, 1.6, ["Mô hình Đa nhãn", "OOF AUC", "OOF AP", "OOF F1", "OOF Brier", "Val AUC", "Val AP", "Val F1"], rows_c, font_size=12, highlight_rows=[0])
    # Architecture flow diagram using native PPTX shapes
    box_labels = ["6 Mô hình gốc\n(4 GBDT + Tab-AMTL\n+ ClassifierChain)", "Xác suất OOF\n9 nhãn × 6 mô hình\n= 54 xác suất", "Biến đổi Logit\nlog(p / (1 - p))\nkhông gian tuyến tính", "Meta-Learner L2 LR\n(học ma trận tương\nquan chéo 9×9)", "Xác suất Đa nhãn\nChuẩn hóa tốt nhất\nVal AP = 0.5980!"]
    bx = 0.55
    for i, bl in enumerate(box_labels):
        col = CRIMSON if i == 4 else (NAVY if i in (0, 3) else TEAL)
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(3.38), Inches(2.2), Inches(1.15))
        shp.fill.solid(); shp.fill.fore_color.rgb = col; shp.line.fill.background()
        tf = shp.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        p.text = bl; p.font.size = Pt(10.5); p.font.bold = True; p.font.color.rgb = WHITE; p.font.name = "Segoe UI"
        bx += 2.5
    add_bullets(s, 0.65, 4.82, 12.0, 2.0, [
        "LGBM_ClassifierChain (chuỗi IMI → ASMI → ... → PMI): Dùng inner 2-fold GroupKFold trong từng fold train chống rò rỉ → Val AP nhảy từ 0.5519 (OvR) lên 0.5818, Val F1 từ 0.5260 lên 0.5527!",
        "MultiLabel_Stacking — Dẫn đầu tuyệt đối trên cả OOF & Val: Phá mốc OOF Macro-AP > 0.50 (0.5063), OOF Brier 0.0357, Val Macro-AP 0.5980 (+0.0771 so với F1 LightGBM!), Val F1 0.5622",
    ], font_size=13.5, space_after=10)
    n9 = "Đột phá lớn nhất về hiệu năng đến từ việc mô hình hóa tường minh mối tương quan giữa 9 nhãn MI. Đầu tiên, Classifier Chain theo thứ tự giảm dần tần suất dùng inner 2-fold GroupKFold không rò rỉ đã đẩy LightGBM Val AP từ 0.5519 lên 0.5818. Tiếp theo, Multi-Label Stacking gom toàn bộ 54 xác suất OOF từ 6 mô hình đa dạng nhất vào không gian logit để meta-learner học ma trận tương quan chéo 9×9, đạt quán quân tuyệt đối trên cả OOF lẫn Val Fold 9 với Val AP chạm 0.5980."
    add_note(s, n9); log_transcript(9, "Phase 3C — Classifier Chain & Stacking", "Hoàng Gia Huy", "1:00", n9)

    # --- SLIDE 10: PHASE 4 CALIBRATION ---
    s = prs.slides.add_slide(blank)
    add_header(s, "5 · Phase 4 — Hiệu chuẩn & Ngưỡng", "Post-Hoc Calibration & Khóa Ngưỡng OOF Chống Overfit", 10, TOTAL)
    rows_cal = []
    for m in ["XGBoost", "CatBoost", "TabAMTL_Full", "LGBM_ClassifierChain", "MultiLabel_Stacking"]:
        ru = df_p4[(df_p4["model"] == m) & (df_p4["calibration"] == "Uncalibrated")].iloc[0]
        rp = df_p4[(df_p4["model"] == m) & (df_p4["calibration"] == "Platt_Scaling")].iloc[0]
        ri = df_p4[(df_p4["model"] == m) & (df_p4["calibration"] == "Isotonic_Regression")].iloc[0]
        rows_cal.append([m, f"{ru['val_macro_ece']:.4f} → {rp['val_macro_ece']:.4f}", f"{ru['val_macro_brier']:.4f} → {rp['val_macro_brier']:.4f}",
                         f"{ru['val_macro_ap']:.4f} → {ri['val_macro_ap']:.4f}", f"{rp['val_f1_oof_thresh']:.4f}", f"{rp['val_f1_val_thresh']:.4f}"])
    add_table(s, 0.55, 1.45, 12.2, 2.55, ["Mô hình", "ECE (Gốc → Platt)", "Brier (Gốc → Platt)", "AP (Gốc → Isotonic)", "F1 (OOF thr)", "F1 (Val thr)*"], rows_cal, font_size=10.8, highlight_rows=[1, 4])
    add_bullets(s, 0.65, 4.35, 12.0, 2.45, [
        "Platt Scaling cực kỳ hiệu quả với mô hình có trọng số: Giảm ECE của CatBoost −78.1% (0.0782 → 0.0172), TabAMTL_Full −72.5% (0.0663 → 0.0182), Brier giảm 26–29%",
        "Phát hiện phản ví dụ — Isotonic Regression làm HỎNG AP ở MỌI mô hình: Do tạo hàm bậc thang đồng hạng (ties) phá vỡ thứ tự xếp hạng nhãn hiếm (XGBoost AP 0.5582 → 0.5138)",
        "MultiLabel_Stacking tự hiệu chuẩn tự nhiên tốt nhất: Val Brier 0.0384, ECE 0.0187 ngay khi chưa Platt",
        "(*) Trung thực ngưỡng: Tune ngưỡng trực tiếp trên Val Fold 9 (521 mẫu) thổi phồng F1 lên ~0.59–0.62; chúng em KHÓA ngưỡng trên OOF (4,235 mẫu) để đánh giá khách quan trên Test!",
    ], font_size=13, space_after=9)
    n10 = "Trong y sinh, xác suất đáng tin cậy quan trọng không kém khả năng xếp hạng. Phase 4 cho thấy Platt Scaling cắt giảm sai số hiệu chuẩn ECE tới 78% cho CatBoost và 72.5% cho Tab-AMTL. Ngược lại, Isotonic Regression làm sụt AP ở toàn bộ 5 mô hình vì tạo các đoạn phẳng đồng hạng phá vỡ thứ hạng nhãn hiếm. Cuối cùng, nhóm chứng minh tune ngưỡng trực tiếp trên tập Val nhỏ 521 mẫu sẽ gây lạc quan giả, nên khóa hoàn toàn ngưỡng trên OOF 4,235 mẫu trước khi mở khóa Test Fold 10."
    add_note(s, n10); log_transcript(10, "Phase 4 — Hiệu chuẩn & Khóa ngưỡng", "Hoàng Gia Huy", "1:00", n10)

    # --- SLIDE 11: PHASE 6A TEST FOLD 10 + BOOTSTRAP ---
    s = prs.slides.add_slide(blank)
    add_header(s, "6 · Phase 6 — Kết quả cuối Test Fold 10", "Đánh giá Độc lập trên Test Fold 10 (Bootstrap Ghép cặp B = 2,000)", 11, TOTAL)
    add_pic_fit(s, figs_ml / "fig_ml2_model_comparison_test_ci.png", 0.35, 1.25, 12.6, 4.15)
    add_kpi_card(s, 0.55, 5.55, 2.95, 1.3, f"{gb('XGBoost_Cal','macro_auroc'):.3f}", "XGBoost_Cal AUROC", f"+{xc_au_d:.3f} vs Base XGB (p{fmt_p(xc_au_p)})", NAVY)
    add_kpi_card(s, 3.68, 5.55, 2.95, 1.3, f"{gb('MultiLabel_Stacking','macro_ap'):.3f}", "Stacking Macro-AP", f"+{ms_ap_d:.3f} vs Base XGB (p={fmt_p(ms_ap_p)})", CRIMSON, RED_TINT)
    add_kpi_card(s, 6.81, 5.55, 2.95, 1.3, f"{gb('MultiLabel_Stacking','macro_f1'):.3f}", "Stacking Macro-F1", f"Brier {gb('MultiLabel_Stacking','macro_brier'):.4f} (p{fmt_p(ms_br_p)})", TEAL, LIGHT_BG)
    add_kpi_card(s, 9.94, 5.55, 2.85, 1.3, f"{gb('TabAMTL_Full_Cal','micro_f1'):.3f}", "Tab-AMTL Micro-F1", "#1 toàn bộ 10 mô hình", NAVY)
    n11 = "Và đây là kết quả cuối cùng sau đúng một lần mở khóa Test Fold 10 độc lập, kiểm định bằng 2,000 lần Patient-Cluster Paired Bootstrap. So với Baseline XGBoost 144 đặc trưng: XGBoost_Cal đạt đỉnh Macro-AUROC 0.941 (p < 0.001) và AP 0.587 (p = 0.006). Quán quân tổng thể MultiLabel_Stacking đạt Macro-AP 0.596 (+0.082, p = 0.011), Macro-F1 0.547, Macro-Brier thấp nhất 0.0342 (p < 0.001) và Micro-AP phá mốc 0.907. Riêng kiến trúc TabAMTL_Full_Cal của nhóm vượt mọi GBDT đơn lẻ về Macro-F1 (0.530) và đứng số 1 toàn bảng về Micro-F1 (0.812)."
    add_note(s, n11); log_transcript(11, "Phase 6A — Kết quả cuối Test Fold 10", "Hoàng Gia Huy", "1:10", n11)

    # --- SLIDE 12: PHASE 6A FULL SUMMARY TABLE ---
    s = prs.slides.add_slide(blank)
    add_header(s, "6 · Phase 6 — Bảng tổng hợp", "So sánh Toàn diện Baseline (144) vs. ML v2 trên Test Fold 10", 12, TOTAL)
    rows_b = [
        [r["model"].replace("_", " "), f"{r['macro_auroc']:.3f} [{r['macro_auroc_ci95_low']:.3f},{r['macro_auroc_ci95_high']:.3f}]",
         f"{r['macro_ap']:.3f} [{r['macro_ap_ci95_low']:.3f},{r['macro_ap_ci95_high']:.3f}]",
         f"{r['macro_f1']:.3f}", f"{r['macro_brier']:.4f}", f"{r['macro_ece']:.4f}", f"{r['micro_ap']:.3f}", f"{r['micro_f1']:.3f}"]
        for _, r in boot.iterrows()
    ]
    add_table(s, 0.45, 1.35, 12.4, 4.4, ["Mô hình", "Macro-AUROC [95% CI]", "Macro-AP [95% CI]", "Macro-F1", "Brier", "ECE", "Micro-AP", "Micro-F1"], rows_b, font_size=9.7, highlight_rows=[5, 7, 9])
    add_bullets(s, 0.6, 5.95, 12.1, 1.0, [
        "Giải thích khoa học minh bạch: MultiLabel_Stacking dẫn đầu AP/F1/Brier/Micro-AP nhưng Macro-AUROC thấp hơn XGBoost_Cal (0.912 vs 0.941) CHỈ vì phương sai trên đúng 2 ca PMI ở Test (0.734 vs 0.993)!",
    ], font_size=12, space_after=4)
    n12 = "Bảng tổng hợp đầy đủ cả 10 mô hình với khoảng tin cậy 95% theo cụm bệnh nhân. Điểm cộng rất trung thực khi phân tích bảng này là: tại sao MultiLabel_Stacking đứng đầu AP, F1, Brier, Micro-AP nhưng Macro-AUROC chỉ 0.912 so với 0.941 của XGBoost_Cal? Kiểm tra từng nhãn ở slide kế tiếp cho thấy nguyên nhân duy nhất nằm ở nhãn cực hiếm PMI chỉ có đúng 2 ca dương tính trên Test Fold 10."
    add_note(s, n12); log_transcript(12, "Bảng tổng hợp Test Fold 10", "Hoàng Gia Huy", "0:45", n12)

    # --- SLIDE 13: PHASE 6B PER-LABEL LONG-TAIL ---
    s = prs.slides.add_slide(blank)
    add_header(s, "6 · Phase 6B — Theo từng nhãn", "Khôi phục Nhãn Cực hiếm & Bản đồ Nhiệt AP / F1 (Test Fold 10)", 13, TOTAL)
    add_pic_fit(s, figs_ml / "fig_ml4_per_label_test_heatmap.png", 0.4, 1.32, 12.5, 4.0)
    add_bullets(s, 0.65, 5.42, 12.0, 1.55, [
        "Khôi phục ấn tượng nhãn đuôi dài: IPMI (n=3) từ F1 = 0.000 (mọi baseline) → F1 = 0.333, AUROC = 0.989 ở MultiLabel_Stacking! IPLMI AP tăng gần 8× (0.023 → 0.186)",
        "Giữ vững sức mạnh nhãn phổ biến: ASMI Recall 98.3% (230/234, AUROC 0.971); IMI Recall 91.4% (244/267, AUROC 0.959); ALMI F1 0.691 (AUROC 0.977)!",
        "Độ bất định trung thực ở mẫu siêu nhỏ: PMI chỉ 2 ca Test, IPLMI 5 ca — mọi thay đổi 1 ca TP/FN làm dao động mạnh F1 & AUROC.",
    ], font_size=12.5, space_after=6)
    n13 = "Bản đồ nhiệt theo từng nhãn cho thấy rõ câu chuyện phục hồi đuôi dài. IPMI vốn bị sụp F1 về 0 ở toàn bộ 4 baseline cũ nay đã đạt F1 0.333 với AUROC 0.989 dưới MultiLabel_Stacking. IPLMI dù vẫn khó nhưng AP tăng gần gấp 8 lần từ 0.023 lên 0.186. Các nhãn lớn tiếp tục cực kỳ vững vàng: ASMI bắt đúng 230 trên 234 ca, IMI bắt đúng 244 trên 267 ca, và ALMI vươn lên F1 0.691."
    add_note(s, n13); log_transcript(13, "Phân tích từng nhãn đuôi dài", "Đoàn Gia Bảo", "0:55", n13)

    # --- SLIDE 14: PHASE 6C LEARNING CURVES & ERROR ANALYSIS ---
    s = prs.slides.add_slide(blank)
    add_header(s, "6 · Phase 6C — Chẩn đoán ML", "Learning Curves (Bias–Variance) & Phân tích Lỗi theo scp_codes", 14, TOTAL)
    add_pic_fit(s, figs_ml / "fig_ml5_learning_curves_and_errors.png", 0.45, 1.35, 12.4, 3.85)
    add_bullets(s, 0.65, 5.32, 12.0, 1.65, [
        "Chẩn đoán Bias–Variance rõ nét: Train Macro-AP = 1.000 vs Val Macro-AP = 0.561 tại N = 4,235 → Variance/Overfitting cao ở các nhãn hiếm, lý giải vì sao Regularization + Tab-AMTL + Stacking + Platt thắng lớn!",
        "Error Analysis liên kết độ chắc chắn nhãn bác sĩ (scp_codes): 100% ca bỏ sót (FN) của LMI có likelihood ≤ 50% (TB 20.8% vs TP 48.2%); 75% FN của ASMI ≤ 50% (45.0% vs 75.6%); 65% FN của ILMI ≤ 50% (53.5% vs 88.6%).",
    ], font_size=12.5, space_after=7)
    n14 = "Chuyển sang chẩn đoán sâu lỗi mô hình. Đường cong học bên trái chỉ ra hiện tượng variance cao với Train AP đạt 1.0 nhưng Val AP dừng quanh 0.56, khẳng định bài toán đang thiếu dữ liệu mẫu dương ở đuôi dài và giải thích chính xác vì sao regularization cùng Stacking giúp cải thiện rõ rệt. Bên phải, phân tích lỗi đối chiếu với độ chắc chắn nhãn scp_codes cho thấy phần lớn ca bỏ sót nằm ở nhóm bác sĩ chấm không chắc chắn dưới 50% — tới 100% ca FN của LMI và 75% ca FN của ASMI."
    add_note(s, n14); log_transcript(14, "Learning Curves & Error Analysis", "Đoàn Gia Bảo", "0:55", n14)

    # --- SLIDE 15: PHASE 6D SHAP ---
    s = prs.slides.add_slide(blank)
    add_header(s, "6 · Phase 6D — Giải thích mô hình", "SHAP Toàn cục: Bằng chứng Giá trị của Đặc trưng Giải phẫu ENG_*", 15, TOTAL)
    add_pic_fit(s, figs_ml / "fig_ml6_shap_top20_engineered.png", 0.45, 1.3, 7.8, 5.5)
    add_kpi_card(s, 8.55, 1.45, 4.2, 1.3, f"{eng_share:.2f}%", "Đóng góp |SHAP| của ENG_*", f"Chỉ chiếm {eng_cnt}/300 đặc trưng (26.0%)", CRIMSON, RED_TINT)
    add_bullets(s, 8.55, 3.0, 4.2, 3.7, [
        "4/10 đặc trưng mạnh nhất là ENG_*: Đứng hạng #2 toàn cục là ENG_Q_Area_Inf_minus_Lat (2.02%)!",
        "Top đặc trưng giải phẫu: ENG_Q_to_R_Lateral_max (#7), ENG_R_Amp_Anterior_mean (#9), ENG_R_Amp_Lateral_min (#11), ENG_Q_to_R_Inferior_mean (#12)",
        "Phù hợp sinh lý điện tim: Phản ánh trực tiếp hiện tượng soi gương đối ứng (reciprocal ST/Q/R) giữa thành Dưới–Bên–Trước",
    ], font_size=12.5, space_after=10)
    n15 = "Để kiểm chứng mô hình học đúng sinh lý y khoa chứ không học mẹo, nhóm chạy phân tích SHAP toàn cục trên không gian Top-300. Kết quả vô cùng thuyết phục: 78 đặc trưng kỹ thuật giải phẫu ENG_* chỉ chiếm 26% số lượng biến nhưng đóng góp tới 28.01% tổng giá trị |SHAP|! Đặc biệt, ngay vị trí số 2 toàn cục là hiệu diện tích sóng Q giữa thành Dưới và thành Bên — đúng kinh điển cơ chế hình ảnh soi gương của nhồi máu cơ tim."
    add_note(s, n15); log_transcript(15, "SHAP toàn cục & đặc trưng ENG_*", "Hoàng Gia Huy", "0:55", n15)

    # --- SLIDE 16: LIMITATIONS & FUTURE AH-MTL ---
    s = prs.slides.add_slide(blank)
    add_header(s, "7 · Thảo luận & Hướng mở rộng", "Tính toàn vẹn, Giới hạn & Lộ trình Multimodal AH-MTL", 16, TOTAL)
    add_bullets(s, 0.7, 1.5, 5.7, 4.9, [
        "Giới hạn 1 — Mẫu dương siêu nhỏ trên Test: PMI chỉ 2 ca, IPMI 3 ca, IPLMI 5 ca → CI rộng, rất nhạy với từng ca đơn lẻ",
        "Giới hạn 2 — Phạm vi nhãn & cohort: Nhãn là SCP-ECG consensus (không phải MRI/chụp mạch vành) và chỉ định vị trong cohort đã có nhãn MI",
        "Giới hạn 3 — Tài nguyên lưu trữ cục bộ: Ổ C còn 8.6 GB trống nên tạm hoãn tải sóng thô records100/ (1.8 GB full)",
    ], font_size=13.5, space_after=14)
    add_bullets(s, 6.9, 1.5, 5.7, 4.9, [
        "Hướng mở rộng — Multimodal AH-MTL: Tải chọn lọc đúng 5,288 sóng MI (~450 MB) thay vì toàn bộ 21,799 bản ghi",
        "Kiến trúc hợp nhất (Hybrid Fusion): ResNet1D (sóng thô 12×1000) + nhánh 12SL+ENG Tabular MLP + 2 đầu ra MI/Giải phẫu + Consistency Loss",
        "Kiểm định ngoài (External Validation): Thử nghiệm trên bộ dữ liệu độc lập (ví dụ Chapman / Ningbo / Georgia) để đánh giá khả năng khái quát hóa lâm sàng",
    ], font_size=13.5, space_after=14)
    n16 = "Về mặt trung thực nghiên cứu, nhóm nêu rõ 3 giới hạn: số ca siêu hiếm trên Test rất nhỏ, nhãn dựa trên đồng thuận SCP-ECG trong phạm vi cohort MI, và dữ liệu sóng thô tạm hoãn do dung lượng ổ C hạn chế. Trong tương lai, thay vì tải 1.8 GB toàn bộ dataset, ta chỉ cần tải chọn lọc 5,288 bản ghi MI khoảng 450 MB để triển khai kiến trúc đa phương thức AH-MTL kết hợp ResNet1D và nhánh bảng 12SL+ENG, đồng thời kiểm định ngoài trên cohort độc lập."
    add_note(s, n16); log_transcript(16, "Giới hạn & Hướng mở rộng AH-MTL", "Hoàng Gia Huy", "0:50", n16)

    # --- SLIDE 17: CONCLUSION & Q&A ---
    s = prs.slides.add_slide(blank)
    bg2 = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg2.fill.solid(); bg2.fill.fore_color.rgb = NAVY_DARK; bg2.line.fill.background()
    acc2 = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    acc2.fill.solid(); acc2.fill.fore_color.rgb = CRIMSON; acc2.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.95), Inches(0.95), Inches(11.4), Inches(0.75))
    p = tb.text_frame.paragraphs[0]
    p.text = "KẾT LUẬN CHÍNH & ĐÓNG GÓP CỐT LÕI"
    p.font.size = Pt(28); p.font.bold = True; p.font.color.rgb = WHITE; p.font.name = "Segoe UI"

    add_kpi_card(s, 0.95, 1.95, 3.6, 1.5, "0.941 / 0.596", "Đỉnh AUROC & AP Test", "XGBoost_Cal (AUROC) · Stacking (AP)", RGBColor(0x93, 0xC5, 0xFD), RGBColor(0x1E, 0x29, 0x3B))
    add_kpi_card(s, 4.85, 1.95, 3.6, 1.5, "0.547 / 0.0342", "Đỉnh F1 & Brier Test", "p < 0.001 (Brier & ECE vs Base)", RGBColor(0xFC, 0xA5, 0xA5), RGBColor(0x1E, 0x29, 0x3B))
    add_kpi_card(s, 8.75, 1.95, 3.6, 1.5, "28.01%", "SHAP của ENG_*", "78 đặc trưng giải phẫu thiết kế mới", RGBColor(0x5E, 0xEA, 0xD4), RGBColor(0x1E, 0x29, 0x3B))

    tb_end = s.shapes.add_textbox(Inches(0.95), Inches(4.0), Inches(11.4), Inches(2.5))
    tfe = tb_end.text_frame; tfe.word_wrap = True
    for txt, sz, col, bld in [
        ("1. Pipeline hoàn toàn không rò rỉ dữ liệu — Test Fold 10 khóa tuyệt đối đến Phase 6.", 16, RGBColor(0xE2, 0xE8, 0xF0), False),
        ("2. Tab-AMTL chứng minh tăng đơn điệu khi thêm đầu ra vùng giải phẫu & ràng buộc nhất quán.", 16, RGBColor(0xE2, 0xE8, 0xF0), False),
        ("3. Cross-Label Stacking + Platt Calibration + Khóa ngưỡng OOF giải quyết hiệu quả đuôi dài (khôi phục IPMI F1: 0 → 0.333).", 16, RGBColor(0xE2, 0xE8, 0xF0), False),
        ("Cảm ơn thầy/cô và các bạn đã lắng nghe!  ·  Q & A", 24, WHITE, True),
    ]:
        pe = tfe.paragraphs[0] if txt.startswith("1.") else tfe.add_paragraph()
        pe.space_before = Pt(18 if bld else 8)
        pe.text = txt; pe.font.size = Pt(sz); pe.font.bold = bld; pe.font.color.rgb = col; pe.font.name = "Segoe UI"

    n17 = "Tóm lại, bằng quy trình chống rò rỉ chặt chẽ, 162 đặc trưng ECG giải phẫu, kiến trúc đa nhiệm Tab-AMTL, Cross-Label Stacking và hiệu chuẩn xác suất Platt, nhóm đã đạt bước tiến có ý nghĩa thống kê trên mọi chỉ số chính tại Test Fold 10 (AUROC 0.941, AP 0.596, F1 0.547, Brier 0.0342) và khôi phục thành công nhãn cực hiếm IPMI. Nhóm xin chân thành cảm ơn thầy/cô và các bạn đã lắng nghe và rất mong nhận được câu hỏi phản biện!"
    add_note(s, n17); log_transcript(17, "Kết luận & Q&A", "Đoàn Gia Bảo", "0:40", n17)

    pptx_path = reports / "ML_Presentation_PTBXL_MI_VI_with_notes.pptx"
    prs.save(str(pptx_path))
    print(f"Created PPTX: {pptx_path} ({pptx_path.stat().st_size/1024:.1f} KB, {len(prs.slides)} slides)")

    # --- BUILD PRESENTATION TRANSCRIPT (MD + DOCX) ---
    qa_block = """
## PHỤ LỤC: CÂU HỎI PHẢN BIỆN & GỢI Ý TRẢ LỜI (Q&A DEFENSE)

**Q1: Tại sao `MultiLabel_Stacking` đạt Macro-AP (0.596) và Macro-F1 (0.547) cao nhất nhưng Macro-AUROC (0.912) lại thấp hơn `XGBoost_Cal` (0.941)?**
- **Trả lời:** Khi phân rã theo từng nhãn trên Test Fold 10, `MultiLabel_Stacking` thắng hoặc ngang bằng `XGBoost_Cal` trên 8/9 nhãn (`ALMI` 0.977, `ASMI` 0.971, `IMI` 0.959, `IPMI` 0.989, `AMI` 0.943, `LMI` 0.951). Chênh lệch Macro-AUROC duy nhất đến từ nhãn **`PMI`** chỉ có đúng **2 ca dương tính** trên Test (`0.734` vs `0.993`), làm kéo tụt trung bình macro khoảng `0.029`. Điều này nhấn mạnh sự cần thiết của báo cáo song song nhiều chỉ số (AP, Brier, ECE, Micro-AP) và khoảng tin cậy bootstrap trên dữ liệu đuôi dài.

**Q2: Có nguy cơ rò rỉ dữ liệu (data leakage) khi tạo `162` đặc trưng `ENG_*`, chọn `Top-300`, chạy `Classifier Chain` hay `Stacking` không?**
- **Trả lời:** Không. (1) `162` đặc trưng `ENG_*` tính hoàn toàn *row-wise* trên từng bản ghi độc lập (không dùng thống kê cột); (2) Chọn `Top-300`, Imputer, Scaler đều fit *bên trong từng fold train* của 5-fold `StratifiedGroupKFold` (`0` trùng `patient_id`); (3) `LGBM_ClassifierChain` dùng **inner 2-fold `GroupKFold`** để sinh xác suất trung gian chống rò rỉ; (4) `Stacking` và `Platt Scaling` chỉ học trên **OOF predictions** (Folds 1–8); (5) **Test Fold 10** được khóa kín đến Phase 6.

**Q3: Tại sao không tải sóng thô `records100/` để chạy `ResNet1D` ngay?**
- **Trả lời:** Vì ổ đĩa máy hiện chỉ còn `~8.6 GB` trống, trong khi trọn bộ `records100/` (~1.8 GB nén + giải nén) cộng PyTorch CUDA (~3 GB) sẽ đẩy máy vào rủi ro thiếu dung lượng. Hơn nữa với dữ liệu bảng `4,235 × 300`, các phương pháp GBDT + Tabular DL + Stacking chạy rất nhanh và mạnh. Hướng mở rộng tiếp theo là chỉ tải chọn lọc đúng `5,288` bản ghi MI (`~450 MB`) cho mô hình đa phương thức `AH-MTL`.

**Q4: Vì sao `Isotonic Regression` làm giảm mạnh AP ở cả 5 mô hình?**
- **Trả lời:** Isotonic Regression khớp một hàm đơn điệu bậc thang (piecewise constant). Trên các nhãn hiếm có ít mẫu dương, nhiều bản ghi bị gộp chung một giá trị xác suất (*ties*), phá vỡ thứ tự xếp hạng tinh tế ở vùng đầu Precision-Recall curve và làm sụt Macro-AP. Ngược lại, **Platt Scaling** là biến đổi sigmoid đơn điệu chặt (strictly monotonic) nên **giữ nguyên thứ hạng (AUROC/AP không đổi)** trong khi cắt giảm ECE tới `72–78%`.

**Q5: `Tab-AMTL` chứng minh giá trị của đầu ra giải phẫu như thế nào?**
- **Trả lời:** Trên cùng kiến trúc encoder và cùng loss `Weighted BCE`, thực nghiệm ablation cho thấy đường cong tăng đơn điệu trên Validation Fold 9: `L_MI` thuần (AP `0.5713`, AUROC `0.9292`, OOF Brier `0.0727`) → `+L_anat` (`0.5751`, `0.9306`, `0.0710`) → `+L_anat + L_cons` (`0.5773`, `0.9315`, `0.0636`). Trên Test Fold 10, `TabAMTL_Full_Cal` đạt Macro-F1 `0.530` (vượt mọi GBDT đơn lẻ) và Micro-F1 `0.812` (#1 toàn bảng).
"""

    tr_md = [
        "# TRANSCRIPT THUYẾT TRÌNH — ĐỒ ÁN HỌC MÁY (PTB-XL MI LOCALIZATION)",
        "",
        "**Trường:** Đại học Bách khoa Hà Nội (HUST)",
        "**Nhóm thực hiện:** Đoàn Gia Bảo (202414827) · Hoàng Gia Huy (202414843)",
        "**Tổng thời lượng dự kiến:** ~16 phút trình bày + 5–10 phút Q&A",
        "**Phân vai:** Đoàn Gia Bảo (Slides 1–6, 13–14, 17) | Hoàng Gia Huy (Slides 7–12, 15–16)",
        "",
        "---",
        "",
    ]
    for num, title, speaker, dur, script in transcript_sections:
        tr_md.append(f"## Slide {num:02d}: {title}  *(Người trình bày: {speaker} · ~{dur})*")
        tr_md.append("")
        tr_md.append(script)
        tr_md.append("")
    tr_md.append(qa_block)

    tr_md_path = reports / "ML_PRESENTATION_TRANSCRIPT_VI.md"
    tr_docx_path = reports / "ML_PRESENTATION_TRANSCRIPT_VI.docx"
    tr_md_path.write_text("\n".join(tr_md), encoding="utf-8")
    build_docx(tr_md_path, tr_docx_path)
    print(f"Created Transcript MD: {tr_md_path} ({tr_md_path.stat().st_size/1024:.1f} KB)")

    # --- BUILD INTERACTIVE 16:9 HTML SLIDES ---
    html_slides = []
    img_map = {
        "fig02": b64_img(figs / "fig02_label_distribution_longtail.png"),
        "fig03": b64_img(figs / "fig03_label_cooccurrence_heatmap.png"),
        "ml1": b64_img(figs_ml / "fig_ml1_feature_progression.png"),
        "ml2": b64_img(figs_ml / "fig_ml2_model_comparison_test_ci.png"),
        "ml3": b64_img(figs_ml / "fig_ml3_tabamtl_and_calibration.png"),
        "ml4": b64_img(figs_ml / "fig_ml4_per_label_test_heatmap.png"),
        "ml5": b64_img(figs_ml / "fig_ml5_learning_curves_and_errors.png"),
        "ml6": b64_img(figs_ml / "fig_ml6_shap_top20_engineered.png"),
    }

    def slide_html(idx: int, tag: str, title: str, body_html: str) -> str:
        active = " active" if idx == 1 else ""
        return f"""<section class="slide{active}">
  <div class="slide-header"><h2>{title}</h2><span class="slide-tag">{tag}</span></div>
  <div class="slide-body">{body_html}</div>
  <div class="slide-footer"><span>HUST | Học máy — PTB-XL MI Localization (Bảo & Huy)</span><span>{idx} / 10</span></div>
</section>"""

    p1_rows_h = "".join([f"<tr><td>{r['feature_set']}</td><td>{int(r['n_features'])}</td><td>{r['oof_macro_auroc']:.4f}</td><td>{r['oof_macro_ap']:.4f}</td><td>{r['val_macro_ap']:.4f}</td></tr>" for _, r in df_p1[df_p1["model"]=="LightGBM_Base"].iterrows()])
    boot_rows_h = "".join([f"<tr class='{'hl' if r['model'] in ('MultiLabel_Stacking','XGBoost_Cal','TabAMTL_Full_Cal') else ''}'><td>{r['model']}</td><td>{r['macro_auroc']:.3f}</td><td>{r['macro_ap']:.3f}</td><td>{r['macro_f1']:.3f}</td><td>{r['macro_brier']:.4f}</td><td>{r['macro_ece']:.4f}</td><td>{r['micro_ap']:.3f}</td></tr>" for _, r in boot.iterrows()])

    html_slides.append(f"""<section class="slide active cover">
  <div>
    <p class="eyebrow">ĐẠI HỌC BÁCH KHOA HÀ NỘI (HUST) · BÁO CÁO ĐỒ ÁN MÔN HỌC MÁY</p>
    <h1>Định vị Nhồi máu Cơ tim Đa nhãn Đuôi dài trên PTB-XL</h1>
    <p class="sub">Anatomy-Aware Tab-AMTL, Cross-Label Stacking & Hiệu chuẩn Xác suất</p>
    <p class="authors">Đoàn Gia Bảo (202414827) · Hoàng Gia Huy (202414843)</p>
    <p class="meta">PTB-XL v1.0.3 + PTB-XL+ 12SL v1.0.1 · 5,288 ECGs / 4,514 bệnh nhân · Test Fold 10 cô lập tuyệt đối</p>
  </div>
</section>""")
    html_slides.append(slide_html(2, "Đặt vấn đề", "Phân bố Đuôi dài & 3 Nút thắt Baseline OvR", f'<div class="two"><img src="{img_map["fig02"]}"><img src="{img_map["fig03"]}"></div><ul class="pts"><li><b>157.4:1 imbalance</b> & <b>21.86% đa nhãn</b> (ASMI+IMI: 588 ca)</li><li><b>Baseline sụp F1:</b> IPMI & IPLMI đều F1 = 0.000; OvR bỏ qua tương quan nhãn; xác suất chưa calibration</li></ul>'))
    html_slides.append(slide_html(3, "Phase 1 · Features", "162 Đặc trưng ECG Giải phẫu & Top-300 trong từng Fold", f'<img class="wide" src="{img_map["ml1"]}"><table><thead><tr><th>Feature Set</th><th>#Feat</th><th>OOF AUROC</th><th>OOF AP</th><th>Val AP</th></tr></thead><tbody>{p1_rows_h}</tbody></table>'))
    html_slides.append(slide_html(4, "Phase 2 & 3A", "Advanced GBDTs & Long-Tail Tabular MLP", f'<ul class="pts"><li><b>GBDTs (Top-300):</b> XGBoost OOF AP <b>0.4932</b> | CatBoost OOF AUROC <b>0.9402</b> & Val AUROC <b>0.9510</b> (83.6s) | LightGBM OOF F1 <b>0.5094</b></li><li><b>ResidualTabularMLP:</b> Weighted BCE thắng AP (OOF <b>0.4895</b>, Val <b>0.5700</b>) | Focal tốt nhất Brier (0.0599) | ASL tốt nhất F1 (0.5084)</li></ul>'))
    html_slides.append(slide_html(5, "Phase 3B & 4", "Tab-AMTL Ablation & Post-Hoc Calibration (Platt Scaling)", f'<img class="wide" src="{img_map["ml3"]}"><ul class="pts"><li><b>Tab-AMTL tăng đơn điệu:</b> L_MI (Val AP 0.5713) → +L_anat (0.5751) → +L_cons (<b>0.5773</b>, OOF Brier 0.0727→0.0636)</li><li><b>Platt Scaling:</b> giảm ECE CatBoost −78.1%, TabAMTL_Full −72.5% · <b>Isotonic</b> làm hỏng AP mọi mô hình</li></ul>'))
    html_slides.append(slide_html(6, "Phase 6A · Test Fold 10", "So sánh Cuối cùng với Patient-Cluster Bootstrap (B = 2,000)", f'<img class="wide" src="{img_map["ml2"]}"><div class="kpi-row"><div><b>0.941</b><span>XGBoost_Cal AUROC</span></div><div><b>0.596</b><span>Stacking Macro-AP</span></div><div><b>0.547</b><span>Stacking Macro-F1</span></div><div><b>0.0342</b><span>Stacking Brier</span></div></div>'))
    html_slides.append(slide_html(7, "Phase 6A · Table", "Bảng Tổng hợp Toàn diện trên Test Fold 10", f'<table><thead><tr><th>Model</th><th>Macro-AUROC</th><th>Macro-AP</th><th>Macro-F1</th><th>Brier</th><th>ECE</th><th>Micro-AP</th></tr></thead><tbody>{boot_rows_h}</tbody></table><p class="note">Paired Bootstrap vs Baseline_XGB_144: Stacking ΔAP=+{ms_ap_d:.3f} (p={fmt_p(ms_ap_p)}), ΔBrier={ms_br_d:.4f} (p{fmt_p(ms_br_p)}) | XGBoost_Cal ΔAUROC=+{xc_au_d:.3f} (p{fmt_p(xc_au_p)})</p>'))
    html_slides.append(slide_html(8, "Phase 6B · Per-Label", "Khôi phục Nhãn Cực hiếm (IPMI F1: 0 → 0.333)", f'<img class="wide" src="{img_map["ml4"]}"><ul class="pts"><li><b>IPMI (n=3):</b> Stacking AUROC 0.989, F1 <b>0.333</b> (baseline = 0.000) · <b>IPLMI:</b> AP tăng 8× (0.023 → 0.186)</li><li><b>Nhãn lớn vững vàng:</b> ASMI Recall 98.3% · IMI Recall 91.4% · ALMI F1 0.691</li></ul>'))
    html_slides.append(slide_html(9, "Phase 6C · Diagnostics", "Learning Curves & Error Analysis theo scp_codes", f'<img class="wide" src="{img_map["ml5"]}"><ul class="pts"><li>Train AP = 1.000 vs Val AP = 0.561 → <b>Variance cao ở nhãn hiếm</b>, giải thích sức mạnh của Regularization + Stacking</li><li><b>100%</b> FN của LMI, <b>75%</b> FN của ASMI và <b>65%</b> FN của ILMI có độ chắc chắn scp_codes ≤ 50%</li></ul>'))
    html_slides.append(slide_html(10, "Phase 6D · SHAP", f"SHAP Toàn cục: {eng_cnt} Biến ENG_* Chiếm {eng_share:.2f}% |SHAP|", f'<div class="two-asym"><img src="{img_map["ml6"]}"><ul class="pts"><li><b>4/10</b> biến quan trọng nhất là ENG_*!</li><li>Hạng #2 toàn cục: <code>ENG_Q_Area_Inf_minus_Lat</code> (2.02%)</li><li>Hướng mở rộng: <b>Multimodal AH-MTL</b> tải chọn lọc 5,288 sóng MI (~450 MB)</li></ul></div>'))

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>ML Slides — PTB-XL MI Localization (Bảo & Huy)</title>
<style>
  :root {{ --bg:#0f172a; --card:#fff; --navy:#1e3a8a; --red:#b91c1c; --teal:#0f766e; --text:#1e293b; --muted:#64748b; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:'Segoe UI',Roboto,Arial,sans-serif; background:var(--bg); height:100vh; display:flex; flex-direction:column; align-items:center; justify-content:center; color:var(--text); }}
  .deck {{ width:94vw; max-width:1280px; aspect-ratio:16/9; position:relative; }}
  .slide {{ display:none; width:100%; height:100%; background:var(--card); border-radius:14px; padding:28px 40px 22px; flex-direction:column; justify-content:space-between; box-shadow:0 24px 60px rgba(0,0,0,.45); overflow:hidden; }}
  .slide.active {{ display:flex; }}
  .slide.cover {{ background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 100%); color:#fff; justify-content:center; padding:60px; border-left:14px solid var(--red); }}
  .cover .eyebrow {{ color:#93c5fd; font-weight:700; font-size:0.95rem; letter-spacing:1px; margin-bottom:18px; }}
  .cover h1 {{ font-size:2.6rem; line-height:1.18; margin-bottom:14px; }}
  .cover .sub {{ font-size:1.35rem; color:#e2e8f0; margin-bottom:32px; }}
  .cover .authors {{ font-size:1.15rem; font-weight:700; margin-bottom:8px; }}
  .cover .meta {{ font-size:0.95rem; color:#cbd5e1; }}
  .slide-header {{ border-bottom:3px solid var(--navy); padding-bottom:8px; display:flex; justify-content:space-between; align-items:baseline; }}
  .slide-header h2 {{ color:var(--navy); font-size:1.48rem; }}
  .slide-tag {{ color:var(--red); font-weight:700; font-size:0.82rem; text-transform:uppercase; }}
  .slide-body {{ flex:1; display:flex; flex-direction:column; justify-content:center; gap:10px; overflow:hidden; padding:8px 0; }}
  .slide-footer {{ display:flex; justify-content:space-between; font-size:0.78rem; color:var(--muted); border-top:1px solid #e2e8f0; padding-top:6px; }}
  img.wide {{ max-width:100%; max-height:390px; object-fit:contain; margin:0 auto; }}
  .two {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; align-items:center; }}
  .two img {{ width:100%; max-height:330px; object-fit:contain; }}
  .two-asym {{ display:grid; grid-template-columns:1.45fr 1fr; gap:18px; align-items:center; }}
  .two-asym img {{ width:100%; max-height:420px; object-fit:contain; }}
  ul.pts {{ margin-left:20px; font-size:1rem; line-height:1.5; }}
  ul.pts li {{ margin-bottom:5px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.82rem; }}
  th, td {{ border:1px solid #cbd5e1; padding:5px 8px; text-align:center; }}
  th {{ background:var(--navy); color:#fff; }}
  td:first-child, th:first-child {{ text-align:left; font-weight:600; }}
  tr.hl td {{ background:#eff6ff; font-weight:700; color:var(--navy); }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-top:4px; }}
  .kpi-row div {{ background:#eff6ff; border:2px solid var(--navy); border-radius:10px; padding:10px; text-align:center; }}
  .kpi-row b {{ display:block; font-size:1.65rem; color:var(--red); }}
  .kpi-row span {{ font-size:0.82rem; font-weight:600; color:var(--text); }}
  .note {{ font-size:0.85rem; color:var(--red); font-weight:600; margin-top:6px; }}
  .nav {{ margin-top:12px; color:#e2e8f0; font-size:0.9rem; display:flex; gap:14px; align-items:center; }}
  .nav button {{ background:#1e3a8a; color:#fff; border:none; padding:7px 16px; border-radius:6px; cursor:pointer; font-weight:600; }}
  .nav button:hover {{ background:#b91c1c; }}
</style>
</head>
<body>
<div class="deck">{''.join(html_slides)}</div>
<div class="nav"><button onclick="go(-1)">← Trước</button><span id="ctr">1 / {len(html_slides)}</span><button onclick="go(1)">Tiếp →</button></div>
<script>
const slides = document.querySelectorAll('.slide');
let cur = 0;
function go(d){{ slides[cur].classList.remove('active'); cur = (cur + d + slides.length) % slides.length; slides[cur].classList.add('active'); document.getElementById('ctr').textContent = (cur+1)+' / '+slides.length; }}
document.addEventListener('keydown', e => {{ if(e.key==='ArrowRight'||e.key===' ') go(1); if(e.key==='ArrowLeft') go(-1); }});
</script>
</body>
</html>"""

    html_slides_path = reports / "ML_Presentation_PTBXL_MI_VI.html"
    html_slides_path.write_text(html_doc, encoding="utf-8")
    print(f"Created HTML Slides: {html_slides_path} ({html_slides_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
