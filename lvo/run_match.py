"""Experiment B: descriptor-matching pipelines under ONE geometric-verification protocol.

For each frame pair (t, t+gap):
  1. features (capped at N, deterministic) are extracted once per frame;
  2. putative matches come from the pipeline's matcher;
  3. matches are split at random (seeded) into a fit half and an evaluation half;
     F is estimated on the fit half only (USAC-MAGSAC, 1 px, conf 0.999);
  4. on the held-out half we report the geometric-consistency rate
     GCR@tau = |{d_S < tau}| / |eval|  (d_S = Sampson distance in px), tau = 1, 3 px,
     and the median held-out Sampson distance.
Also reported: in-sample inlier ratio (for comparison), keypoints, matches,
match ratio = matches / min(kp_t, kp_t+gap), and per-stage times.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lvo import paths as P  # noqa: E402
from lvo.core import apply_degradation, make_detector, read_gray_frames, sampson_distance  # noqa: E402

PIPES = {
    # name: (detector, matcher)
    "SIFT+NN": ("SIFT", "ratio_l2"),
    "ORB+NN": ("ORB", "ratio_hamming"),
    "AKAZE+NN": ("AKAZE", "ratio_hamming"),
    "SuperPoint+MNN": ("SuperPoint", "mnn_torch"),
    "SuperPoint+SuperGlue": ("SuperPoint", "superglue"),
    "XFeat+MNN": ("XFeat", "xfeat_mnn"),
}
RATIO = 0.8
MIN_MATCHES = 16


class Matcher:
    def __init__(self, kind, weights, device):
        self.kind, self.device = kind, device
        if kind == "ratio_l2":
            self.bf = cv2.BFMatcher(cv2.NORM_L2)
        elif kind == "ratio_hamming":
            self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        elif kind == "superglue":
            import torch
            sys.path.insert(0, weights + "/SuperGluePretrainedNetwork-master")
            from models.superglue import SuperGlue  # noqa
            self.torch = torch
            self.sg = SuperGlue({"weights": "outdoor", "sinkhorn_iterations": 20,
                                 "match_threshold": 0.2}).eval().to(device)
        else:
            import torch
            self.torch = torch

    def __call__(self, f0, f1, shape, det=None):
        if len(f0.pts) < 2 or len(f1.pts) < 2:
            return np.zeros(0, int), np.zeros(0, int)
        if self.kind.startswith("ratio"):
            kn = self.bf.knnMatch(f0.desc, f1.desc, k=2)
            i0, i1 = [], []
            for m in kn:
                if len(m) == 2 and m[0].distance < RATIO * m[1].distance:
                    i0.append(m[0].queryIdx)
                    i1.append(m[0].trainIdx)
            return np.array(i0, int), np.array(i1, int)
        torch = self.torch
        with torch.inference_mode():
            if self.kind == "mnn_torch":
                d0 = torch.nn.functional.normalize(f0.desc, dim=0)
                d1 = torch.nn.functional.normalize(f1.desc, dim=0)
                sim = d0.t() @ d1
                a = sim.argmax(1)
                b = sim.argmax(0)
                i0 = torch.arange(len(a), device=a.device)
                ok = b[a] == i0
                return i0[ok].cpu().numpy(), a[ok].cpu().numpy()
            if self.kind == "xfeat_mnn":
                i0, i1 = det.model.match(f0.desc, f1.desc, min_cossim=0.82)
                return i0.cpu().numpy(), i1.cpu().numpy()
            if self.kind == "superglue":
                h, w = shape
                dev = self.device
                img = torch.zeros(1, 1, h, w, device=dev)
                data = {"image0": img, "image1": img,
                        "keypoints0": torch.from_numpy(f0.pts)[None].to(dev),
                        "keypoints1": torch.from_numpy(f1.pts)[None].to(dev),
                        "scores0": torch.from_numpy(f0.scores)[None].to(dev),
                        "scores1": torch.from_numpy(f1.scores)[None].to(dev),
                        "descriptors0": f0.desc[None], "descriptors1": f1.desc[None]}
                out = self.sg(data)
                m0 = out["matches0"][0].cpu().numpy()
                i0 = np.nonzero(m0 > -1)[0]
                return i0, m0[i0]
        raise ValueError(self.kind)


def estimate_F(a, b):
    """USAC-MAGSAC (1 px); falls back to classic RANSAC if MAGSAC returns no model."""
    try:
        F, inl = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
        if F is not None and F.shape == (3, 3):
            return F, inl, 0
    except cv2.error:
        pass
    try:
        F, inl = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.0, 0.999, 10000)
    except cv2.error:
        return None, None, 2          # degenerate pair: counted as a verification failure
    if F is not None and F.shape != (3, 3):
        F = F[:3]
    return F, inl, 1


def sync(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def run(args):
    frames = read_gray_frames(args.video, args.max_frames, args.scale)
    frames = apply_degradation(frames, args.deg, args.sev, seed=args.seed)
    h, w = frames[0].shape
    gt = None
    if args.gt_dir:
        from scipy.spatial import cKDTree
        from lvo.gt import GT
        gt = GT(args.gt_dir, preload=False)
    det_name, mkind = PIPES[args.pipe]
    det = make_detector(det_name, args.n, args.weights, args.device)
    matcher = Matcher(mkind, args.weights, args.device)
    f_w = det.detect(frames[0], describe=True)       # warm-up, excluded
    matcher(f_w, f_w, (h, w), det)

    cache = {}

    def feats(t):
        if t not in cache:
            cache[t] = det.detect(frames[t], describe=True)
            for k in [k for k in cache if k < t - args.gap]:
                del cache[k]
        return cache[t]

    rows = []
    for t in range(0, len(frames) - args.gap, args.stride):
        f0 = feats(t)
        f1 = feats(t + args.gap)
        sync(args.device)
        t0 = time.perf_counter()
        i0, i1 = matcher(f0, f1, (h, w), det)
        sync(args.device)
        t_match = time.perf_counter() - t0
        r = dict(frame=t, kp0=len(f0.pts), kp1=len(f1.pts), matches=len(i0),
                 match_ratio=len(i0) / max(1, min(len(f0.pts), len(f1.pts))),
                 t_detect_ms=f1.t_detect * 1e3, t_match_ms=t_match * 1e3,
                 gcr1=np.nan, gcr3=np.nan, sampson_med=np.nan, insample_inlier=np.nan, t_verify_ms=np.nan, verify_fallback=np.nan)
        if len(i0) >= MIN_MATCHES:
            x0, x1 = f0.pts[i0].astype(np.float64), f1.pts[i1].astype(np.float64)
            rng = np.random.default_rng(args.seed * 7919 + t)
            perm = rng.permutation(len(i0))
            fit, ev = perm[: len(perm) // 2], perm[len(perm) // 2:]
            t1 = time.perf_counter()
            F, _, fb = estimate_F(x0[fit], x1[fit])
            r["verify_fallback"] = fb
            r["t_verify_ms"] = (time.perf_counter() - t1) * 1e3
            if F is not None and F.shape == (3, 3):
                d = sampson_distance(F, x0[ev], x1[ev])
                r.update(gcr1=float(np.mean(d < 1.0)), gcr3=float(np.mean(d < 3.0)),
                         sampson_med=float(np.median(d)))
                Fa, inl, _ = estimate_F(x0, x1)
                if inl is not None and len(inl) == len(x0):
                    r["insample_inlier"] = float(inl.mean())
        if gt is not None:
            # true repeatability: kp0 lifted with GT depth, projected into t+gap (visible, unoccluded);
            # repeated if a kp1 lies within 3 px.  True MMA@tau: matches whose x1 is within tau px of
            # the GT projection of x0 (matches with invalid GT depth are excluded).
            X0, ok0 = gt.lift(t, f0.pts.astype(np.float64))
            uv, vis = gt.project(t + args.gap, X0)
            sel = ok0 & vis
            if sel.any() and len(f1.pts):
                dd, _ = cKDTree(f1.pts).query(uv[sel])
                r["rep_gt"] = float(np.mean(dd < 3.0))
            else:
                r["rep_gt"] = np.nan
            if len(i0):
                mval = sel[i0]
                if mval.any():
                    em = np.linalg.norm(f1.pts[i1][mval] - uv[i0][mval], axis=1)
                    r["mma1_gt"] = float(np.mean(em < 1.0))
                    r["mma3_gt"] = float(np.mean(em < 3.0))
                    r["match_err_med_gt"] = float(np.median(em))
            for k in ("mma1_gt", "mma3_gt", "match_err_med_gt"):
                r.setdefault(k, np.nan)
        rows.append(r)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"pairs_{args.tag}.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    def med(k):
        v = np.array([r[k] for r in rows], float)
        return float(np.nanmedian(v)) if np.isfinite(v).any() else None

    summ = dict(config=vars(args), pairs=len(rows),
                **{k + "_median": med(k) for k in ["kp0", "matches", "match_ratio", "gcr1", "gcr3",
                                                     "sampson_med", "insample_inlier", "t_detect_ms",
                                                     "t_match_ms", "t_verify_ms", "rep_gt", "mma1_gt", "mma3_gt",
                                                     "match_err_med_gt"] if k in rows[0]},
                fail_frac=float(np.mean([r["matches"] < MIN_MATCHES for r in rows])))
    with open(os.path.join(args.out, f"summary_{args.tag}.json"), "w") as fh:
        json.dump(summ, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--pipe", required=True, choices=list(PIPES))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--gap", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--deg", default=None)
    ap.add_argument("--sev", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--weights", default=P.WEIGHTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gt-dir", default=None)
    run(ap.parse_args())
