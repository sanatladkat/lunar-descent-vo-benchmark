"""Experiment C: relate front-end diagnostics to ground-truth tracking and pose error.

For one rendered sequence (optionally degraded), every detector initialises the
same KLT tracker (lvo.run_klt with --save-history).  Then, per frame t:
  * true tracking error of each active track: e = || x_t - pi_t(X) ||, where X is
    the track's birth pixel lifted to 3D with the GT depth/pose of its birth frame;
  * drift rate: fraction of active tracks with e > 2 px;
  * relative pose from tracks common to (t-gap, t) with the common essential-matrix
    back-end -> rotation error (deg) and translation-direction error (deg);
  * front-end diagnostics from run_klt (entropy, coverage, jitter_mc, accel_raw,
    cond8, fb_precision, active) + mean age of active tracks.
Rows are written per frame; analysis (blocks, correlations) is done in stats.py.
"""
from __future__ import annotations

from lvo import paths as P
import argparse
import csv
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lvo.gt import GT, dir_err_deg, essential_pose, rot_err_deg  # noqa: E402

DETS = ["GFTT", "ORB", "SIFT", "AKAZE", "KAZE", "MSER", "SuperPoint", "XFeat"]
GAPS = (5, 15)
DRIFT_PX = 2.0


def evaluate(gt: GT, hist_npz: str, frames_csv: str):
    h = np.load(hist_npz)
    t, tid, x, y = h["t"], h["id"], h["x"], h["y"]
    order = np.lexsort((t, tid))
    t, tid, x, y = t[order], tid[order], x[order], y[order]
    bounds = np.concatenate([[0], np.nonzero(np.diff(tid))[0] + 1, [len(tid)]])
    err = np.full(len(t), np.nan)
    age = np.zeros(len(t))
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        b = int(t[s0])
        X, ok = gt.lift(b, np.array([[x[s0], y[s0]]]))
        age[s0:s1] = t[s0:s1] - b
        if not ok[0]:
            continue
        # project into each frame of the track (vectorised over frames of this track)
        for k in range(s0, s1):
            uv, vis = gt.project(int(t[k]), X, check_occlusion=False)
            err[k] = np.hypot(uv[0, 0] - x[k], uv[0, 1] - y[k])
    fr = {int(r["frame"]): r for r in csv.DictReader(open(frames_csv))}
    T = int(t.max())
    pos = {}
    for k in range(len(t)):
        pos.setdefault(int(t[k]), {})[int(tid[k])] = (x[k], y[k])
    rows = []
    for f in range(T + 1):
        m = t == f
        e = err[m]
        e = e[np.isfinite(e)]
        r = dict(frame=f, gt_err_med=float(np.median(e)) if len(e) else np.nan,
                 gt_err_p90=float(np.percentile(e, 90)) if len(e) else np.nan,
                 drift_frac=float(np.mean(e > DRIFT_PX)) if len(e) else np.nan,
                 age_mean=float(age[m].mean()) if m.any() else np.nan,
                 )
        for GAP in GAPS:
            sfx = f"_g{GAP}"
            r.update({"rot_err" + sfx: np.nan, "tdir_err" + sfx: np.nan, "ess_inlier" + sfx: np.nan, "n_pair" + sfx: 0})
            if f >= GAP and (f - GAP) in pos and f in pos:
                a, b = pos[f - GAP], pos[f]
                common = sorted(set(a) & set(b))
                r["n_pair" + sfx] = len(common)
                if len(common) >= 8:
                    x1 = np.array([a[i] for i in common], np.float64)
                    x2 = np.array([b[i] for i in common], np.float64)
                    est = essential_pose(gt.K, x1, x2)
                    if est is not None:
                        Rg, tg = gt.rel_pose(f - GAP, f)
                        r["rot_err" + sfx] = rot_err_deg(est[0], Rg)
                        r["tdir_err" + sfx] = dir_err_deg(est[1], tg)
                        r["ess_inlier" + sfx] = est[2]
        src = fr.get(f, {})
        for k in ("active", "entropy", "coverage", "jitter_mc", "accel_raw", "cond8", "fb_precision", "flow_median"):
            r[k] = float(src[k]) if k in src and src[k] not in ("", "nan") else np.nan
        rows.append(r)
    return rows


def main(a):
    gt = GT(a.seq)
    name = os.path.basename(a.seq.rstrip("\\/"))
    cond = f"{a.deg}{a.sev}" if a.deg else "nom"
    os.makedirs(a.out, exist_ok=True)
    for d in a.dets.split(","):
        tag = f"{name}_{d}_{cond}"
        outcsv = os.path.join(a.out, f"gt_{tag}.csv")
        if os.path.exists(outcsv):
            continue
        cmd = [sys.executable, "-m", "lvo.run_klt", "--video", os.path.join(a.seq, "img"), "--det", d,
               "--n", str(a.n), "--policy", "periodic", "--out", a.out, "--tag", tag, "--save-history"]
        if a.deg:
            cmd += ["--deg", a.deg, "--sev", str(a.sev)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(tag, "KLT FAIL", r.stderr[-500:], flush=True)
            continue
        rows = evaluate(gt, os.path.join(a.out, f"hist_{tag}.npz"), os.path.join(a.out, f"frames_{tag}.csv"))
        with open(outcsv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        e = np.array([r["rot_err_g5"] for r in rows], float)
        g = np.array([r["gt_err_med"] for r in rows], float)
        print(f"{tag}: rot_err_med={np.nanmedian(e):.4f} deg gt_err_med={np.nanmedian(g):.3f} px", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--dets", default=",".join(DETS))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--deg", default=None)
    ap.add_argument("--sev", type=float, default=0.0)
    ap.add_argument("--out", default=P.GT)
    main(ap.parse_args())
