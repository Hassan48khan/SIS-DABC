"""Figure: three BUSI test images, CPS vs SIS + DABC, predictions and Grad-CAM maps.
Usage: python gradcam_figure.py <gradcam_dir> <out.pdf> idx1 idx2 idx3
Columns: input with GT contour | CPS prediction | CPS Grad-CAM | Ours (SIS + DABC) prediction | Ours Grad-CAM.
Reference contours red, predicted contours yellow (as in the other qualitative figures).
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

D, OUT = sys.argv[1], sys.argv[2]
IDX = [int(v) for v in sys.argv[3:]]
M = np.load(os.path.join(D, "maps.npz"))
df = pd.read_csv(os.path.join(D, "gradcam_per_image.csv")).set_index("idx")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "mathtext.fontset": "stix"})

def contour(ax, m, color, lw=1.1):
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw)

cols = ["Input with GT", "CPS prediction", "CPS Grad-CAM", "Ours prediction", "Ours Grad-CAM"]
fig, axes = plt.subplots(len(IDX), 5, figsize=(7.2, 1.5 * len(IDX) + 0.35))
for r, k in enumerate(IDX):
    x, y = M[f"x_{k}"], M[f"y_{k}"] > 0.5
    row = df.loc[k]
    panels = [("in", None), ("cps", "prob"), ("cps", "cam"), ("ours", "prob"), ("ours", "cam")]
    for c, (m, t) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(x, cmap="gray", vmin=0, vmax=1)
        if t is None:
            contour(ax, y, "red")
            ax.text(4, 250, f"{row['cls']}", color="white", fontsize=7, va="bottom")
        elif t == "prob":
            contour(ax, y, "red", 0.9)
            contour(ax, M[f"{m}_{k}_prob"] > 0.5, "yellow")
            ax.text(4, 250, f"Dice {100 * row[f'dice_{m}']:.1f}%", color="white", fontsize=7, va="bottom")
        else:
            ax.imshow(M[f"{m}_{k}_cam"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            contour(ax, y, "white", 0.8)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(cols[c], fontsize=8.5)
        for s in ax.spines.values():
            s.set_linewidth(0.6)
        if m == "ours":
            for s in ax.spines.values():
                s.set_edgecolor("#2F5D8A"); s.set_linewidth(1.4)
plt.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.03, hspace=0.04)
fig.savefig(OUT, dpi=300)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=200)
print("saved", OUT)
