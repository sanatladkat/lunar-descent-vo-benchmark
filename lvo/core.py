"""Core utilities: frame source, degradations, detectors, metrics.

All randomness is seeded; all detectors return points sorted by
(-response, y, x) so that the feature cap is deterministic.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Frame source
# --------------------------------------------------------------------------


def read_gray_frames(path: str, max_frames: int | None = None, scale: float = 1.0):
    """Decode a video (or a directory of PNG frames) into uint8 grayscale frames."""
    import os
    if os.path.isdir(path):
        names = sorted(n for n in os.listdir(path) if n.endswith(".png"))[:max_frames]
        out = [cv2.imread(os.path.join(path, n), cv2.IMREAD_GRAYSCALE) for n in names]
        if scale != 1.0:
            out = [cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for g in out]
        return out
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if scale != 1.0:
            g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(g)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return frames


# --------------------------------------------------------------------------
# Degradations (operate on float radiance proxy in [0,1]; output uint8)
# severity s in [0,1]; s = 0 returns the nominal frame.
# --------------------------------------------------------------------------

READ_NOISE = 2.0 / 255.0  # sensor read-noise std (8-bit DN 2)


def _quantize(x: np.ndarray, rng: np.random.Generator, noise: bool = True) -> np.ndarray:
    if noise:
        x = x + rng.normal(0.0, READ_NOISE, x.shape)
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def degrade_lowlight(img: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    """Low-illumination / shadow-dominated exposure.

    I' = Q( (I/255)^gamma + n ),  gamma = 1 + 1.5 s,  n ~ N(0, sigma_r^2)
    The gamma term compresses the dark-tone range (as in grazing-sun terrain
    with large shadowed fractions); read noise and 8-bit quantisation then
    remove weak gradients in the darkened regions.  s = 1 gives gamma = 2.5.
    """
    if s <= 0:
        return img
    x = (img.astype(np.float32) / 255.0) ** (1.0 + 1.5 * s)
    return _quantize(x, rng)


def degrade_glare(img: np.ndarray, s: float, rng: np.random.Generator,
                  center=(1.15, -0.15), sigma_frac=0.6, peak=0.6) -> np.ndarray:
    """Veiling glare (stray light from an off-axis source).

    I' = Q( I/255 + s * peak * exp(-||u - c||^2 / (2 (sigma_frac * W)^2)) + n )
    c is a fixed off-image source position (normalised by width/height).
    Additive low-frequency veil reduces local contrast and saturates
    bright regions near the source.
    """
    if s <= 0:
        return img
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = center[0] * w, center[1] * h
    veil = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (sigma_frac * w) ** 2))
    x = img.astype(np.float32) / 255.0 + s * peak * veil
    return _quantize(x, rng)


def degrade_bloom(img: np.ndarray, s: float, rng: np.random.Generator,
                  sigma_px=6.0, spill=1.0) -> np.ndarray:
    """Over-exposure with saturation and charge blooming.

    E = k I/255, k = 1 + s (exposure gain; up to 1 stop of over-exposure)
    B = spill * G_sigma * max(E - 1, 0)   (excess charge spreads to neighbours)
    I' = Q( min(E + B, 1) + n )
    Pixels above full-well (E > 1) clip, and their excess bleeds into
    adjacent pixels, enlarging the saturated, gradient-free regions.
    """
    if s <= 0:
        return img
    k = 1.0 + 1.0 * s
    e = k * img.astype(np.float32) / 255.0
    excess = np.maximum(e - 1.0, 0.0)
    b = spill * cv2.GaussianBlur(excess, (0, 0), sigma_px)
    return _quantize(np.minimum(e + b, 1.0), rng)


def degrade_noise(img: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    """Shot + read noise at reduced signal (photon-limited imaging).

    I' = Q( Poisson(I/255 * N_e) / N_e + n ), N_e = 4000 / (1 + 19 s) electrons at white.
    """
    if s <= 0:
        return img
    ne = 4000.0 / (1.0 + 19.0 * s)
    x = rng.poisson(img.astype(np.float32) / 255.0 * ne) / ne
    return _quantize(x, rng)


DEGRADATIONS = {
    "lowlight": degrade_lowlight,
    "glare": degrade_glare,
    "bloom": degrade_bloom,
    "noise": degrade_noise,
}


def apply_degradation(frames, kind: str | None, s: float, seed: int = 0):
    if kind is None or s <= 0:
        return frames
    fn = DEGRADATIONS[kind]
    out = []
    for i, f in enumerate(frames):
        rng = np.random.default_rng(seed * 100003 + i)
        out.append(fn(f, s, rng))
    return out


# --------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------


def _sort_cap(pts: np.ndarray, resp: np.ndarray, n: int):
    """Deterministic cap: sort by (-response, y, x), keep first n."""
    if len(pts) == 0:
        return pts.reshape(0, 2).astype(np.float32), resp.astype(np.float32), np.arange(0)
    order = np.lexsort((pts[:, 0], pts[:, 1], -resp))
    order = order[:n] if n > 0 else order
    return pts[order].astype(np.float32), resp[order].astype(np.float32), order


def _kp_to_arrays(kps):
    if not kps:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    pts = np.array([k.pt for k in kps], np.float32)
    resp = np.array([k.response for k in kps], np.float32)
    return pts, resp


@dataclass
class Features:
    pts: np.ndarray            # (N,2) float32, x,y
    scores: np.ndarray         # (N,)
    desc: object = None        # np.ndarray or torch tensor
    t_detect: float = 0.0      # seconds (detection + description)


class OpenCVDetector:
    """Classical detectors with optional descriptors."""

    def __init__(self, name: str, n: int, native: bool = False):
        self.name, self.n, self.native = name, n, native
        nf = 0 if native else n
        if name == "GFTT":
            self.det = None
            self.desc = cv2.ORB_create(nfeatures=max(n, 1))
        elif name == "ORB":
            self.det = cv2.ORB_create(nfeatures=500 if native else n)
            self.desc = self.det
        elif name == "SIFT":
            self.det = cv2.SIFT_create(nfeatures=nf)
            self.desc = self.det
        elif name == "AKAZE":
            self.det = cv2.AKAZE_create() if native else cv2.AKAZE_create(threshold=1e-4)
            self.desc = self.det
        elif name == "KAZE":
            self.det = cv2.KAZE_create() if native else cv2.KAZE_create(threshold=1e-4)
            self.desc = self.det
        elif name == "MSER":
            self.det = cv2.MSER_create()
            self.desc = cv2.ORB_create(nfeatures=max(n, 1))
        else:
            raise ValueError(name)

    def detect(self, img: np.ndarray, mask: np.ndarray | None = None, n: int | None = None,
               describe: bool = False) -> Features:
        n = self.n if n is None else n
        t0 = time.perf_counter()
        if self.name == "GFTT":
            c = cv2.goodFeaturesToTrack(img, maxCorners=(1000 if self.native else n), qualityLevel=0.01,
                                        minDistance=7, mask=mask, blockSize=7)
            pts = c.reshape(-1, 2).astype(np.float32) if c is not None else np.zeros((0, 2), np.float32)
            # goodFeaturesToTrack returns points in descending quality order
            resp = np.linspace(1.0, 0.0, len(pts), endpoint=False).astype(np.float32)
            kps = [cv2.KeyPoint(float(x), float(y), 7.0, -1, float(r)) for (x, y), r in zip(pts, resp)]
        elif self.name == "MSER":
            kps = list(self.det.detect(img, mask))
            for k in kps:
                k.response = k.size  # MSER has no response; rank by region size
        else:
            kps = list(self.det.detect(img, mask))
        pts, resp = _kp_to_arrays(kps)
        pts, resp, order = _sort_cap(pts, resp, n)
        kps = [kps[i] for i in order]
        desc = None
        if describe and len(kps):
            kps, desc = self.desc.compute(img, kps)
            pts, resp = _kp_to_arrays(kps)
        return Features(pts, resp, desc, time.perf_counter() - t0)


class SuperPointDetector:
    def __init__(self, n: int, repo: str, device: str = "cuda", native: bool = False):
        import sys
        import torch
        sys.path.insert(0, repo)
        from models.superpoint import SuperPoint  # noqa
        self.torch = torch
        self.device = device
        self.n = n
        self.name = "SuperPoint"
        cfg = {"nms_radius": 4, "keypoint_threshold": 0.005, "max_keypoints": -1}
        self.model = SuperPoint(cfg).eval().to(device)
        self.native = native

    def detect(self, img, mask=None, n=None, describe=False) -> Features:
        torch = self.torch
        n = self.n if n is None else n
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            x = torch.from_numpy(img).float().div(255.0)[None, None].to(self.device)
            out = self.model({"image": x})
            if self.device == "cuda":
                torch.cuda.synchronize()
        kp = out["keypoints"][0].cpu().numpy().astype(np.float32)
        sc = out["scores"][0].cpu().numpy().astype(np.float32)
        de = out["descriptors"][0]  # (256, N) on device
        if mask is not None and len(kp):
            keep = mask[np.clip(kp[:, 1].astype(int), 0, mask.shape[0] - 1),
                        np.clip(kp[:, 0].astype(int), 0, mask.shape[1] - 1)] > 0
            kp, sc, de = kp[keep], sc[keep], de[:, torch.from_numpy(keep).to(de.device)]
        kp, sc, order = _sort_cap(kp, sc, n)
        de = de[:, torch.from_numpy(order).to(de.device)] if len(order) else de[:, :0]
        return Features(kp, sc, de if describe else None, time.perf_counter() - t0)


class XFeatDetector:
    def __init__(self, n: int, repo: str, device: str = "cuda", native: bool = False):
        import sys
        import torch
        sys.path.insert(0, repo)
        from modules.xfeat import XFeat  # noqa
        self.torch = torch
        self.device = device
        self.n = n
        self.name = "XFeat"
        self.native = native
        self.model = XFeat(weights=repo + "/weights/xfeat.pt", top_k=(4096 if native else 8000))
        self.model.dev = torch.device(device)
        self.model.net = self.model.net.to(device)

    def detect(self, img, mask=None, n=None, describe=False) -> Features:
        torch = self.torch
        n = self.n if n is None else n
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.detectAndCompute(img[..., None], top_k=(4096 if self.native else 8000))[0]
            if self.device == "cuda":
                torch.cuda.synchronize()
        kp = out["keypoints"].cpu().numpy().astype(np.float32)
        sc = out["scores"].cpu().numpy().astype(np.float32)
        de = out["descriptors"]  # (N,64)
        if mask is not None and len(kp):
            keep = mask[np.clip(kp[:, 1].astype(int), 0, mask.shape[0] - 1),
                        np.clip(kp[:, 0].astype(int), 0, mask.shape[1] - 1)] > 0
            kp, sc, de = kp[keep], sc[keep], de[torch.from_numpy(keep).to(de.device)]
        kp, sc, order = _sort_cap(kp, sc, n)
        de = de[torch.from_numpy(order).to(de.device)] if len(order) else de[:0]
        return Features(kp, sc, de if describe else None, time.perf_counter() - t0)


def make_detector(name: str, n: int, weights_dir: str, device: str = "cuda", native: bool = False):
    if name == "SuperPoint":
        return SuperPointDetector(n, weights_dir + "/SuperGluePretrainedNetwork-master", device, native)
    if name == "XFeat":
        return XFeatDetector(n, weights_dir + "/accelerated_features-main", device, native)
    return OpenCVDetector(name, n, native)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def spatial_entropy(pts: np.ndarray, w: int, h: int, gx: int = 16, gy: int = 9):
    """Normalised Shannon entropy of keypoint occupancy on a gx x gy grid.

    H_n = -(1/log K) sum_i p_i log p_i, K = gx*gy, p_i = n_i / N; empty cells
    contribute 0 (0 log 0 := 0).  Also returns the occupied-cell fraction.
    Returns (nan, 0) when N = 0.
    """
    if len(pts) == 0:
        return float("nan"), 0.0
    cx = np.clip((pts[:, 0] / w * gx).astype(int), 0, gx - 1)
    cy = np.clip((pts[:, 1] / h * gy).astype(int), 0, gy - 1)
    counts = np.bincount(cy * gx + cx, minlength=gx * gy).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    hn = float(-(p * np.log(p)).sum() / math.log(gx * gy))
    return hn, float((counts > 0).mean())


def sampson_distance(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """First-order geometric (Sampson) distance in pixels.

    d = |x2^T F x1| / sqrt( (F x1)_1^2 + (F x1)_2^2 + (F^T x2)_1^2 + (F^T x2)_2^2 )
    (square root of the squared Sampson error, so d has units of pixels).
    """
    X1 = np.hstack([x1, np.ones((len(x1), 1))])
    X2 = np.hstack([x2, np.ones((len(x2), 1))])
    Fx1 = X1 @ F.T
    Ftx2 = X2 @ F
    num = np.abs(np.sum(X2 * Fx1, axis=1))
    den = np.sqrt(Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2) + 1e-12
    return num / den


def eight_point_condition(x1: np.ndarray, x2: np.ndarray) -> float:
    """Condition indicator of the normalised eight-point system.

    Builds the Hartley-normalised N x 9 design matrix A of x2^T F x1 = 0 and
    returns log10(sigma_1 / sigma_8).  Large values indicate a poorly
    constrained epipolar geometry (e.g. clustered or near-degenerate
    correspondences).  nan if fewer than 8 correspondences.
    """
    if len(x1) < 8:
        return float("nan")

    def norm(x):
        c = x.mean(0)
        d = np.sqrt(((x - c) ** 2).sum(1)).mean() + 1e-12
        s = math.sqrt(2) / d
        return (x - c) * s

    a, b = norm(x1.astype(np.float64)), norm(x2.astype(np.float64))
    A = np.column_stack([b[:, 0] * a[:, 0], b[:, 0] * a[:, 1], b[:, 0],
                         b[:, 1] * a[:, 0], b[:, 1] * a[:, 1], b[:, 1],
                         a[:, 0], a[:, 1], np.ones(len(a))])
    s = np.linalg.svd(A, compute_uv=False)
    return float(math.log10(s[0] / max(s[7], 1e-15)))
