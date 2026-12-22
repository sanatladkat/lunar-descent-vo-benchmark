"""Figures: degradation models x severities; SVS and GT sample frames."""
import os
from lvo import paths as P
import numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lvo.core import read_gray_frames, DEGRADATIONS
OUT = P.FIGS; import os; os.makedirs(OUT, exist_ok=True)
fr = read_gray_frames(P.VIDEO)
f = fr[500]
sev = [0, 0.25, 0.5, 0.75, 1.0]; names = {"lowlight": "Low illumination", "glare": "Veiling glare", "bloom": "Over-exposure + blooming", "noise": "Photon-limited noise"}
fig, ax = plt.subplots(4, 5, figsize=(15, 6.4))
for r, (k, fn) in enumerate(DEGRADATIONS.items()):
    for c, s in enumerate(sev):
        img = f if s == 0 else fn(f, s, np.random.default_rng(500))
        ax[r, c].imshow(img, cmap="gray", vmin=0, vmax=255); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0: ax[r, c].set_title(f"s = {s}", fontsize=12)
        if c == 0: ax[r, c].set_ylabel(names[k], fontsize=10)
plt.tight_layout(); plt.savefig(OUT + r"\fig_degradations.png", dpi=200); plt.close()
fig, ax = plt.subplots(1, 4, figsize=(16, 2.6))
for a, i in zip(ax, (0, 300, 600, 899)):
    a.imshow(fr[i], cmap="gray", vmin=0, vmax=255); a.set_title(f"frame {i}"); a.axis("off")
plt.tight_layout(); plt.savefig(OUT + r"\fig_svs_frames.png", dpi=200); plt.close()
seqs = [s for s in ("obl_el15", "obl_el30", "ter_el15", "ter_el30") if os.path.exists(os.path.join(P.RENDER, s, "gt.json"))]
if seqs:
    fig, ax = plt.subplots(len(seqs), 3, figsize=(13, 2.5 * len(seqs)), squeeze=False)
    for r, s in enumerate(seqs):
        for c, i in enumerate((0, 225, 449)):
            ax[r, c].imshow(cv2.imread(os.path.join(P.RENDER, s, "img", f"{i:06d}.png"), 0), cmap="gray", vmin=0, vmax=255)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if c == 0: ax[r, c].set_ylabel(s.replace("_el", " / Sun ") + "°", fontsize=10)
            if r == 0: ax[r, c].set_title(f"frame {i}")
    plt.tight_layout(); plt.savefig(OUT + r"\fig_gt_frames.png", dpi=200); plt.close()
print("ok", seqs)
