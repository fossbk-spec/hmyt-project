# -*- coding: utf-8 -*-
"""Fig. 1 of the final paper: the pipeline (data -> preprocessing -> feature extraction -> classification -> evaluation).

    python fig_pipeline.py            writes fig_pipeline.png (300 dpi) next to this script

Added on 12 December 2026 at the instructor's request (system architecture diagram). Every fact in the boxes is
stated in the Methods section of the paper (III-A to III-D); the same steps are on the pipeline slide.
Colours and text sizes follow the other figures of the paper (results/final_cv/analysis/report_figures.py).
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, SURF = '#1f1f1e', '#6b6a63', '#ffffff'
FILL, DATA_FILL = '#f3f2ee', '#ffffff'

# (title, groups of lines); a small gap separates the groups
STAGES = [
    ('Data', [['HMS (Kaggle)', '17,089 recordings,', '1,950 patients'],
              ['One 10 s window', 'per recording'],
              ['Label: expert votes', 'over 6 classes']]),
    ('1. Preprocessing', [['200 Hz, 60 Hz notch,', '0.3–75 Hz band-pass'],
                          ['16 bipolar chains'],
                          ['Median/IQR scaling', 'fitted on training', 'windows only']]),
    ('2. Feature extraction', [['Band power: 5 bands', '× 16 chains, log and', 'relative (160)'],
                               ['MiniRocket: ~10,000', 'random-convolution', 'features'],
                               ['1D CNN: learns its', 'own from 16 × 2,000', 'samples']]),
    ('3. Classification', [['LR, LightGBM, TabPFN', 'on band power'],
                           ['LR on MiniRocket,', 'and on both'],
                           ['1D CNN, ± fine-tuning', 'on ≥ 10-vote windows'],
                           ['N = 100 … all', 'Output: 6 class', 'probabilities']]),
    ('4. Evaluation', [['10 patient-disjoint', 'folds'],
                       ['KL on windows', 'with ≥ 10 votes'],
                       ['95% CI over patients,', 'paired differences'],
                       ['AUC, calibration,', 'SHAP, Grad-CAM']]),
]

W, H = 7.0, 1.62                       # inches: full page width of the two-column paper
GAP = 0.14
BW = (W - GAP * (len(STAGES) - 1)) / len(STAGES)
TOP, BOTTOM = H - 0.02, 0.02
TITLE_PT, BODY_PT, LINE = 6.9, 6.4, 0.112   # LINE: line height in inches at BODY_PT

fig = plt.figure(figsize=(W, H), facecolor=SURF)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')

for k, (title, groups) in enumerate(STAGES):
    x = k * (BW + GAP)
    data = k == 0
    ax.add_patch(FancyBboxPatch((x + 0.02, BOTTOM), BW - 0.04, TOP - BOTTOM, boxstyle='round,pad=0,rounding_size=0.06',
                                facecolor=DATA_FILL if data else FILL, edgecolor=MUTED,
                                linewidth=0.7, linestyle=(0, (3, 2)) if data else '-'))
    ax.text(x + 0.07, TOP - 0.09, title, fontsize=TITLE_PT, fontweight='bold', color=INK, va='top', ha='left')
    y = TOP - 0.32
    for g in groups:
        for line in g:
            ax.text(x + 0.07, y, line, fontsize=BODY_PT, color=INK, va='top', ha='left')
            y -= LINE
        y -= 0.045
    assert y > BOTTOM, 'box %d overflows' % k
    if k < len(STAGES) - 1:
        yc = (TOP + BOTTOM) / 2
        ax.add_patch(FancyArrowPatch((x + BW - 0.01, yc), (x + BW + GAP + 0.01, yc), arrowstyle='-|>',
                                     mutation_scale=7, color=MUTED, linewidth=0.9))

out = os.path.join(HERE, 'fig_pipeline.png')
fig.savefig(out, dpi=300, facecolor=SURF)
print('wrote', out)
