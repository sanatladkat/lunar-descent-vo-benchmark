"""Diagnostic: true tracking error vs track age; GT self-consistency check."""
import sys, numpy as np
from lvo.gt import GT
seq, hist = sys.argv[1], sys.argv[2]
gt = GT(seq, preload=False)
h = np.load(hist); t, tid, x, y = h["t"], h["id"], h["x"], h["y"]
o = np.lexsort((t, tid)); t, tid, x, y = t[o], tid[o], x[o], y[o]
b = np.concatenate([[0], np.nonzero(np.diff(tid))[0] + 1, [len(tid)]])
rng = np.random.default_rng(0); pick = rng.choice(len(b) - 1, size=min(400, len(b) - 1), replace=False)
by_age = {}
for j in pick:
    s0, s1 = b[j], b[j + 1]
    X, ok = gt.lift(int(t[s0]), np.array([[x[s0], y[s0]]]))
    if not ok[0]: continue
    for k in range(s0, min(s1, s0 + 121)):
        uv, _ = gt.project(int(t[k]), X, check_occlusion=False)
        by_age.setdefault(int(t[k] - t[s0]), []).append(np.hypot(uv[0, 0] - x[k], uv[0, 1] - y[k]))
for a in (0, 1, 2, 5, 10, 20, 40, 80, 120):
    if a in by_age: print(f"age {a:3d}: n={len(by_age[a]):4d} median={np.median(by_age[a]):.3f} p90={np.percentile(by_age[a], 90):.3f}")
# self-consistency: lift a grid in frame 0, project into frame 1, compare with dense LK flow of the images
import cv2
i0 = cv2.imread(seq + r"\img\000000.png", 0); i1 = cv2.imread(seq + r"\img\000001.png", 0)
g = np.stack(np.meshgrid(np.arange(100, 1180, 60), np.arange(80, 640, 60)), -1).reshape(-1, 2).astype(np.float32)
X, ok = gt.lift(0, g.astype(np.float64)); uv, vis = gt.project(1, X)
p1, st, _ = cv2.calcOpticalFlowPyrLK(i0, i1, g.reshape(-1, 1, 2), None, winSize=(31, 31), maxLevel=3)
m = ok & vis & (st.ravel() == 1)
d = np.linalg.norm(p1.reshape(-1, 2)[m] - uv[m], axis=1)
print("GT flow vs LK flow, frame0->1: median", np.median(d), "p90", np.percentile(d, 90), "mean GT flow", np.median(np.linalg.norm(uv[m] - g[m], axis=1)))
