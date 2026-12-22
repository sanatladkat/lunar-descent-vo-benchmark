"""Ground-truth helpers for rendered sequences (poses + z-depth)."""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np


class GT:
    def __init__(self, seq_dir: str, preload: bool = True):
        with open(os.path.join(seq_dir, "gt.json")) as fh:
            g = json.load(fh)
        self.K = np.array(g["K"])
        self.Kinv = np.linalg.inv(self.K)
        self.R = [np.array(r) for r in g["R_wc"]]
        self.C = [np.array(c) for c in g["C"]]
        self.W, self.H = g["width"], g["height"]
        self.dir = seq_dir
        self._depth = {}
        if preload:
            for k in range(len(self.R)):
                self.depth(k)

    def depth(self, k):
        if k not in self._depth:
            self._depth[k] = np.load(os.path.join(self.dir, "depth", f"{k:06d}.npy"))
        return self._depth[k]

    def lift(self, k, pts):
        """Back-project pixels of frame k to world points.  Returns (X, valid).

        valid = finite depth and no depth discontinuity in the 3x3 neighbourhood
        (> 2 % relative change), so points on occlusion boundaries are excluded.
        """
        D = self.depth(k)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 1, self.W - 2)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 1, self.H - 2)
        nb = np.stack([D[yi + dy, xi + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
        z = cv2.remap(D.astype(np.float32), pts[:, 0:1].astype(np.float32), pts[:, 1:2].astype(np.float32),
                      cv2.INTER_LINEAR).ravel()
        valid = np.isfinite(nb).all(1) & ((nb.max(1) - nb.min(1)) < 0.02 * nb.min(1)) & np.isfinite(z)
        z = np.where(valid, z, 1.0)
        ray = np.column_stack([pts, np.ones(len(pts))]) @ self.Kinv.T
        Xc = ray * z[:, None]
        Xw = Xc @ self.R[k].T + self.C[k]
        return Xw, valid

    def project(self, k, Xw, check_occlusion=True):
        """Project world points into frame k.  Returns (uv, visible)."""
        Xc = (Xw - self.C[k]) @ self.R[k]
        z = Xc[:, 2]
        uv = (Xc @ self.K.T)[:, :2] / np.where(z > 1e-6, z, 1e-6)[:, None]
        vis = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= self.W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= self.H - 1)
        if check_occlusion and vis.any():
            D = self.depth(k)
            ui = np.clip(np.round(uv[:, 0]).astype(int), 0, self.W - 1)
            vi = np.clip(np.round(uv[:, 1]).astype(int), 0, self.H - 1)
            vis &= z <= D[vi, ui] * 1.01 + 0.5
        return uv, vis

    def rel_pose(self, a, b):
        """Relative motion from frame a to frame b in OpenCV convention: X_b = R X_a + t."""
        R = self.R[b].T @ self.R[a]
        t = self.R[b].T @ (self.C[a] - self.C[b])
        return R, t


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def dir_err_deg(ta, tb):
    na, nb = np.linalg.norm(ta), np.linalg.norm(tb)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    c = float(ta @ tb / (na * nb))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def essential_pose(K, x1, x2, thresh=1.0):
    """Common two-view back-end: 5-point RANSAC essential matrix + cheirality."""
    if len(x1) < 8:
        return None
    E, inl = cv2.findEssentialMat(x1, x2, K, cv2.RANSAC, 0.999, thresh)
    if E is None or E.shape[1] != 3 or inl is None:
        return None
    ratio = float((inl.ravel() > 0).mean())
    # Cheirality: the default recoverPose treats points beyond 50 baselines as at infinity and
    # discards them; at descent ranges (depth/baseline ~ 80-400) that leaves almost no points to
    # choose among the four (R, t) decompositions, producing ~180 deg rotation flips.  Use an
    # effectively unbounded distance threshold, and if RANSAC returns several E candidates keep
    # the one with the most points in front of both cameras.
    m = inl.ravel() > 0
    Ki = np.linalg.inv(K)
    h1 = (Ki @ np.c_[x1[m], np.ones(m.sum())].T)[:2]
    h2 = (Ki @ np.c_[x2[m], np.ones(m.sum())].T)[:2]
    P0 = np.eye(3, 4)
    best = None
    for k in range(E.shape[0] // 3):
        R1, R2, tt = cv2.decomposeEssentialMat(E[3 * k:3 * k + 3])
        for R, t in ((R1, tt), (R1, -tt), (R2, tt), (R2, -tt)):
            X = cv2.triangulatePoints(P0, np.c_[R, t], h1, h2)
            X = X[:3] / X[3]
            z1, z2 = X[2], (R @ X + t)[2]
            n = int(np.sum((z1 > 0) & (z2 > 0)))
            if best is None or n > best[0]:
                best = (n, R, t)
    n, R, t = best
    return R, t.ravel(), ratio
