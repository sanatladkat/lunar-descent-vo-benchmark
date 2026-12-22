"""Experiment A: every detector initialises the SAME pyramidal KLT tracker.

Outputs (in --out):
  frames_<tag>.csv   per-frame metrics
  tracks_<tag>.csv   per-track lifetime, birth/death, termination reason
  summary_<tag>.json run configuration + aggregate values
Track length L = (last frame observed) - (birth frame) = number of successful
frame-to-frame KLT steps; tracks alive at the final frame are right-censored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lvo import paths as P  # noqa: E402
from lvo.core import (apply_degradation, eight_point_condition, make_detector,  # noqa: E402
                      read_gray_frames, spatial_entropy)

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
          minEigThreshold=1e-4)
FB_THRESH = 1.0   # px, forward-backward consistency threshold
BORDER = 8        # px, tracks closer than this to the image edge are terminated
MIN_DIST = 7      # px, exclusion radius around active tracks when replenishing
COND_GAP = 5      # frames, baseline for eight-point conditioning


def run(args):
    frames = read_gray_frames(args.video, args.max_frames, args.scale)
    frames = apply_degradation(frames, args.deg, args.sev, seed=args.seed)
    h, w = frames[0].shape
    det = make_detector(args.det, args.n, args.weights, args.device, args.native)

    # warm-up (excluded from timing): first call initialises CUDA kernels / caches
    f_w = det.detect(frames[0], n=(-1 if args.native else None))
    if args.native:
        # native operating point: default detector parameters; the target number of active
        # tracks is the number of features the detector returns on the first frame (<= 5000)
        args.n = int(min(len(f_w.pts), 5000))
        det.n = args.n

    next_id = 0
    ids = np.zeros(0, np.int64)
    pts = np.zeros((0, 2), np.float32)
    births = {}
    reason = {}
    last_seen = {}
    hist_t, hist_id, hist_x, hist_y = [], [], [], []
    rows = []

    def add_features(img, t):
        nonlocal next_id, ids, pts
        need = args.n - len(pts)
        if need <= 0:
            return 0, 0.0
        mask = np.full((h, w), 255, np.uint8)
        for x, y in pts:
            cv2.circle(mask, (int(round(x)), int(round(y))), MIN_DIST, 0, -1)
        cv2.rectangle(mask, (0, 0), (w - 1, h - 1), 0, BORDER)
        f = det.detect(img, mask=mask, n=need)
        newp = f.pts[:need]
        k = len(newp)
        new_ids = np.arange(next_id, next_id + k)
        next_id += k
        for i in new_ids:
            births[int(i)] = t
        ids = np.concatenate([ids, new_ids])
        pts = np.vstack([pts, newp]).astype(np.float32)
        return k, f.t_detect

    def record(t):
        hist_t.append(np.full(len(ids), t, np.int32))
        hist_id.append(ids.copy())
        hist_x.append(pts[:, 0].copy())
        hist_y.append(pts[:, 1].copy())
        for i in ids:
            last_seen[int(i)] = t

    n_new, t_det = add_features(frames[0], 0)
    record(0)
    hn, cov = spatial_entropy(pts, w, h)
    rows.append(dict(frame=0, active=len(ids), new=n_new, attempted=0, lost=0, fb_fail=0, border=0,
                     fb_precision=np.nan, entropy=hn, coverage=cov, t_klt_ms=0.0, t_detect_ms=t_det * 1e3,
                     detected=1))

    for t in range(1, len(frames)):
        prev, cur = frames[t - 1], frames[t]
        attempted = len(pts)
        t0 = time.perf_counter()
        if attempted:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts.reshape(-1, 1, 2), None, **LK)
            p0b, stb, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **LK)
            p1 = p1.reshape(-1, 2)
            fb = np.linalg.norm(p0b.reshape(-1, 2) - pts, axis=1)
            st = st.ravel().astype(bool)
            stb = stb.ravel().astype(bool)
            lost = ~st
            fbf = st & (~stb | (fb > FB_THRESH))
            inb = (p1[:, 0] >= BORDER) & (p1[:, 0] < w - BORDER) & (p1[:, 1] >= BORDER) & (p1[:, 1] < h - BORDER)
            brd = st & ~fbf & ~inb
            keep = st & ~fbf & inb
        else:
            keep = lost = fbf = brd = st = np.zeros(0, bool)
            p1 = pts
        t_klt = time.perf_counter() - t0
        for i in ids[lost]:
            reason[int(i)] = "lost"
        for i in ids[fbf]:
            reason[int(i)] = "fb"
        for i in ids[brd]:
            reason[int(i)] = "border"
        fb_ok = int((st & ~fbf).sum()) if attempted else 0
        ids, pts = ids[keep], p1[keep].astype(np.float32)

        n_new, t_det, detected = 0, 0.0, 0
        if args.policy == "periodic" and t % args.every == 0:
            n_new, t_det = add_features(cur, t)
            detected = 1
        elif args.policy == "none" and len(pts) == 0 and args.allow_restart:
            n_new, t_det = add_features(cur, t)
            detected = 1
        record(t)
        hn, cov = spatial_entropy(pts, w, h)
        rows.append(dict(frame=t, active=len(ids), new=n_new, attempted=attempted,
                         lost=int(lost.sum()), fb_fail=int(fbf.sum()), border=int(brd.sum()),
                         fb_precision=(fb_ok / int(st.sum())) if attempted and st.sum() else np.nan,
                         entropy=hn, coverage=cov, t_klt_ms=t_klt * 1e3, t_detect_ms=t_det * 1e3,
                         detected=detected))

    T = len(frames) - 1
    for i in ids:
        reason[int(i)] = "censored"

    # ---------------- offline trajectory metrics -----------------
    ht = np.concatenate(hist_t)
    hid = np.concatenate(hist_id)
    hx = np.concatenate(hist_x)
    hy = np.concatenate(hist_y)
    order = np.lexsort((ht, hid))
    ht, hid, hx, hy = ht[order], hid[order], hx[order], hy[order]
    # consecutive samples of the same track
    same1 = (hid[1:] == hid[:-1]) & (ht[1:] == ht[:-1] + 1)
    # velocity v_t = x_t - x_{t-1}, assigned to t
    vel_idx = np.nonzero(same1)[0] + 1
    vx = np.full(len(ht), np.nan)
    vy = np.full(len(ht), np.nan)
    vx[vel_idx] = hx[vel_idx] - hx[vel_idx - 1]
    vy[vel_idx] = hy[vel_idx] - hy[vel_idx - 1]
    # acceleration a_t = x_{t+1} - 2 x_t + x_{t-1}, assigned to t
    same2 = np.zeros(len(ht), bool)
    same2[1:-1] = same1[:-1] & same1[1:]
    ax = np.full(len(ht), np.nan)
    ay = np.full(len(ht), np.nan)
    c = np.nonzero(same2)[0]
    ax[c] = hx[c + 1] - 2 * hx[c] + hx[c - 1]
    ay[c] = hy[c + 1] - 2 * hy[c] + hy[c - 1]

    jit_mc = np.full(T + 1, np.nan)
    jit_raw = np.full(T + 1, np.nan)
    flow_med = np.full(T + 1, np.nan)
    cond = np.full(T + 1, np.nan)
    by_t = {}
    for k in range(len(ht)):
        by_t.setdefault(int(ht[k]), []).append(k)
    pos_by_t = {t_: {int(hid[k]): (hx[k], hy[k]) for k in ks} for t_, ks in by_t.items()}
    for t_, ks in by_t.items():
        ks = np.array(ks)
        v = np.hypot(vx[ks], vy[ks])
        if np.isfinite(v).any():
            flow_med[t_] = np.nanmedian(v)
        ka = ks[np.isfinite(ax[ks])]
        if len(ka) >= 11:
            P = np.column_stack([hx[ka], hy[ka]])
            A = np.column_stack([ax[ka], ay[ka]])
            tree = cKDTree(P)
            _, nn = tree.query(P, k=11)
            loc = np.median(A[nn[:, 1:]], axis=1)   # neighbours' median acceleration (camera-induced)
            jit_mc[t_] = float(np.median(np.linalg.norm(A - loc, axis=1)))
            jit_raw[t_] = float(np.median(np.linalg.norm(A, axis=1)))
        if t_ >= COND_GAP and (t_ - COND_GAP) in pos_by_t:
            a, b = pos_by_t[t_ - COND_GAP], pos_by_t[t_]
            common = sorted(set(a) & set(b))
            if len(common) >= 8:
                x1 = np.array([a[i] for i in common])
                x2 = np.array([b[i] for i in common])
                cond[t_] = eight_point_condition(x1, x2)

    # legacy magnitude-std jitter (Eq. 2 of the previous version), per track, W = 5
    legacy = []
    speed = np.hypot(vx, vy)
    bounds = np.concatenate([[0], np.nonzero(np.diff(hid))[0] + 1, [len(hid)]])
    for s0, s1 in zip(bounds[:-1], bounds[1:]):   # hid is sorted, so each segment is one track
        mag = speed[s0:s1]
        mag = mag[np.isfinite(mag)]
        if len(mag) >= 5:
            win = np.lib.stride_tricks.sliding_window_view(mag, 5)
            legacy.append(win.std(axis=1).mean())

    import csv
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag
    if args.save_history:
        np.savez_compressed(os.path.join(args.out, f"hist_{tag}.npz"), t=ht, id=hid, x=hx, y=hy)
    for r, jm, jr, fm, cd in zip(rows, jit_mc, jit_raw, flow_med, cond):
        r.update(jitter_mc=jm, accel_raw=jr, flow_median=fm, cond8=cd)
    with open(os.path.join(args.out, f"frames_{tag}.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    trk = []
    for i, b in births.items():
        d = last_seen.get(i, b)
        trk.append((i, b, d, d - b, reason.get(i, "censored")))
    with open(os.path.join(args.out, f"tracks_{tag}.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "birth", "last", "length", "end"])
        wr.writerows(trk)
    L = np.array([r[3] for r in trk])
    summ = dict(config=vars(args), lk=str(LK), fb_thresh=FB_THRESH, border=BORDER, min_dist=MIN_DIST,
                frames=len(frames), width=w, height=h, n_tracks=len(trk),
                track_len_mean=float(L.mean()), track_len_median=float(np.median(L)), track_len_max=int(L.max()),
                jitter_mc_median=float(np.nanmedian(jit_mc)), legacy_jitter_mean=float(np.mean(legacy)) if legacy else None,
                entropy_mean=float(np.nanmean([r["entropy"] for r in rows])),
                fb_precision_mean=float(np.nanmean([r["fb_precision"] for r in rows])),
                cond8_median=float(np.nanmedian(cond)),
                t_klt_ms_median=float(np.median([r["t_klt_ms"] for r in rows[1:]])),
                t_detect_ms_median=float(np.median([r["t_detect_ms"] for r in rows if r["detected"]])),
                end_reasons={k: int(v) for k, v in zip(*np.unique([r[4] for r in trk], return_counts=True))})
    with open(os.path.join(args.out, f"summary_{tag}.json"), "w") as fh:
        json.dump(summ, fh, indent=1, default=str)
    print(json.dumps({k: summ[k] for k in summ if k not in ("config", "lk")}, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--policy", choices=["none", "periodic"], default="periodic")
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--allow-restart", action="store_true")
    ap.add_argument("--deg", default=None)
    ap.add_argument("--sev", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--weights", default=P.WEIGHTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--save-history", action="store_true")
    run(ap.parse_args())
