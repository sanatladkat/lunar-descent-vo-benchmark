"""Physically based rendering of lunar descent sequences with exact ground truth.

Terrain: LROC NAC DTM of the Apollo 17 / Taurus-Littrow site (NAC_DTM_APOLLO17,
5 m/post), 20 x 20 km crop containing the Lee-Lincoln scarp.  Sub-DTM detail
is added as procedural bump/albedo texture (geometry is NOT displaced, so the
stored depth is exactly the rendered geometry).

Rendering: GPU height-field ray marching (Lipschitz-safe steps), cast shadows by
secondary rays to the Sun, Lunar-Lambert reflectance (McEwen 1996 phase
function), Gaussian optical PSF, shot + read noise, 8-bit quantisation, fixed
exposure per sequence.

Output per sequence (D:/lunarvo/data/render/<name>/):
  img/000000.png ...      8-bit grayscale frames
  depth/000000.npy ...    float32 z-depth (camera frame, metres); inf = sky
  gt.json                 K, image size, per-frame R_wc (camera-to-world), C (centre), sun dir
World frame: x east, y north, z up (metres).  Camera frame: OpenCV (x right, y down, z forward).
"""
from __future__ import annotations

from lvo import paths as P
import argparse
import json
import math
import os

import cv2
import numpy as np
import rasterio
import torch
import torch.nn.functional as Fnn
from rasterio.windows import Window

DTM = P.DTM
CROP = (2600, 4600, 4000, 4000)   # col0, row0, width, height (pixels of 5 m)
SP = 5.0
LIP = 1.2                          # max |grad h| bound used for safe ray steps
dev = "cuda"


def load_terrain():
    with rasterio.open(DTM) as ds:
        z = ds.read(1, window=Window(*CROP)).astype(np.float32)
    assert np.isfinite(z).all() and (z > -1e4).all(), "crop contains no-data"
    z = z[::-1].copy()                     # row 0 = south, so +y is north
    z -= z.min()
    t = torch.from_numpy(z).to(dev)[None, None]
    gy, gx = torch.gradient(t[0, 0], spacing=SP)
    return t, torch.stack([gx, gy])[None], z.shape


class Terrain:
    def __init__(self):
        self.h, self.g, (self.H, self.W) = load_terrain()
        self.zmax = float(self.h.max())
        self.extent = ((self.W - 1) * SP, (self.H - 1) * SP)

    def _grid(self, xy):
        gx = xy[..., 0] / self.extent[0] * 2 - 1
        gy = xy[..., 1] / self.extent[1] * 2 - 1
        return torch.stack([gx, gy], -1).view(1, 1, -1, 2)

    def height(self, xy):
        return Fnn.grid_sample(self.h, self._grid(xy), align_corners=True, padding_mode="border").view(-1)

    def grad(self, xy):
        return Fnn.grid_sample(self.g, self._grid(xy), align_corners=True, padding_mode="border").view(2, -1).t()

    def inside(self, xy):
        return (xy[..., 0] >= 0) & (xy[..., 0] <= self.extent[0]) & (xy[..., 1] >= 0) & (xy[..., 1] <= self.extent[1])


# ---------------------------- procedural detail ------------------------------

def _hash(ix, iy, seed):
    n = (ix * 374761393 + iy * 668265263 + seed * 2147483647) & 0x7FFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0x7FFFFFFF
    return (n & 0xFFFF).float() / 65535.0 * 2 - 1


def value_noise(xy, scale, seed):
    p = xy / scale
    i = torch.floor(p)
    f = p - i
    i = i.long()
    u = f * f * (3 - 2 * f)
    a = _hash(i[:, 0], i[:, 1], seed)
    b = _hash(i[:, 0] + 1, i[:, 1], seed)
    c = _hash(i[:, 0], i[:, 1] + 1, seed)
    d = _hash(i[:, 0] + 1, i[:, 1] + 1, seed)
    return (a * (1 - u[:, 0]) + b * u[:, 0]) * (1 - u[:, 1]) + (c * (1 - u[:, 0]) + d * u[:, 0]) * u[:, 1]


def fbm(xy, base, octaves, amp, seed, fp=None):
    """Fractal value noise.  With a per-sample pixel footprint fp (m/pixel), octaves whose
    wavelength is below 2 fp are faded out (linear LOD fade between 4 fp and 2 fp) so the
    texture is band-limited to the pixel grid and does not alias/shimmer between frames."""
    out = torch.zeros(len(xy), device=xy.device)
    s, a = base, amp
    for o in range(octaves):
        w = 1.0 if fp is None else ((s / (2.0 * fp)) - 1.0).clamp(0.0, 1.0)
        out = out + a * w * value_noise(xy, s, seed + o)
        s, a = s * 0.5, a * 0.55
    return out


def detail_grad(xy, fp=None, seed=11):
    """Gradient of procedural micro-relief (0.25-8 m scales, ~0.3 m rms), band-limited by fp."""
    e = 0.05
    h0 = fbm(xy, 8.0, 6, 0.35, seed, fp)
    hx = fbm(xy + torch.tensor([e, 0.0], device=xy.device), 8.0, 6, 0.35, seed, fp)
    hy = fbm(xy + torch.tensor([0.0, e], device=xy.device), 8.0, 6, 0.35, seed, fp)
    return torch.stack([(hx - h0) / e, (hy - h0) / e], 1)


def albedo(xy, fp=None, seed=101):
    return 0.12 * (1 + 0.22 * fbm(xy, 60.0, 7, 1.0, seed, fp))


def lunar_lambert_L(alpha_deg):
    a = alpha_deg
    return 1 - 0.019 * a + 2.42e-4 * a ** 2 - 1.46e-6 * a ** 3


# ---------------------------- ray marching ----------------------------------

def march(ter, o, d, steps=500, tmax=60000.0):
    """First intersection of rays o + t d with the height field. Returns t (inf if miss)."""
    n = d.shape[0]
    t = torch.zeros(n, device=dev)
    # start where the ray enters z <= zmax
    above = o[:, 2] > ter.zmax
    t0 = torch.where((d[:, 2] < 0) & above, (o[:, 2] - ter.zmax) / (-d[:, 2]), torch.zeros_like(t))
    t = t0.clone()
    hit = torch.zeros(n, dtype=torch.bool, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    dxy = torch.linalg.norm(d[:, :2], dim=1)
    denom = (LIP * dxy - d[:, 2]).clamp(min=1e-3)
    for _ in range(steps):
        idx = torch.nonzero(alive & ~hit).squeeze(1)
        if len(idx) == 0:
            break
        p = o[idx] + t[idx, None] * d[idx]
        h = ter.height(p[:, :2])
        dz = p[:, 2] - h
        newhit = dz < 0.05
        hit[idx[newhit]] = True
        out = (~ter.inside(p[:, :2])) | (t[idx] > tmax) | ((d[idx, 2] >= 0) & (p[:, 2] > ter.zmax))
        alive[idx[out & ~newhit]] = False
        step = (dz / denom[idx]).clamp(min=0.02)
        upd = ~newhit & ~out
        t[idx[upd]] += step[upd]
    # one secant refinement for hits
    hi = torch.nonzero(hit).squeeze(1)
    if len(hi):
        for _ in range(4):
            p = o[hi] + t[hi, None] * d[hi]
            dz = p[:, 2] - ter.height(p[:, :2])
            t[hi] += dz / (denom[hi] * 2)
    t[~hit] = float("inf")
    return t


def in_shadow(ter, p, s, steps=200):
    n = p.shape[0]
    o = p + torch.tensor([0, 0, 0.3], device=dev)
    sv = s[None].expand(n, 3)
    t = torch.zeros(n, device=dev)
    sh = torch.zeros(n, dtype=torch.bool, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    denom = max(LIP * math.hypot(float(s[0]), float(s[1])) - float(s[2]), 1e-3)
    for _ in range(steps):
        idx = torch.nonzero(alive).squeeze(1)
        if len(idx) == 0:
            break
        q = o[idx] + t[idx, None] * sv[idx]
        dz = q[:, 2] - ter.height(q[:, :2])
        blocked = dz < 0
        sh[idx[blocked]] = True
        done = blocked | (q[:, 2] > ter.zmax) | ~ter.inside(q[:, :2])
        alive[idx[done]] = False
        t[idx[~done]] += (dz[~done] / denom).clamp(min=0.5, max=400.0)
    return sh


# ---------------------------- camera / trajectory ---------------------------

def rot_from(heading, off_nadir, roll=0.0, pitch_j=0.0, yaw_j=0.0):
    f = np.array([math.sin(off_nadir) * math.cos(heading), math.sin(off_nadir) * math.sin(heading), -math.cos(off_nadir)])
    xr = np.array([math.sin(heading), -math.cos(heading), 0.0])
    y = np.cross(f, xr)
    R = np.column_stack([xr, y, f])          # camera-to-world
    Rj = cv2.Rodrigues(np.array([pitch_j, yaw_j, roll]))[0]
    return R @ Rj


TRAJ = {
    # name: start (x,y) fraction of crop, heading deg, AGL start/end m, horizontal speed m/s,
    #       off-nadir start/end deg
    "oblique": dict(start=(0.22, 0.30), heading=60.0, agl=(2000.0, 900.0), vh=150.0, nadir=(40.0, 25.0)),
    "terminal": dict(start=(0.40, 0.45), heading=20.0, agl=(1200.0, 250.0), vh=40.0, nadir=(12.0, 8.0)),
}


def trajectory(ter, cfg, n, fps):
    xs, Rs = [], []
    x0 = np.array([cfg["start"][0] * ter.extent[0], cfg["start"][1] * ter.extent[1]])
    hd = math.radians(cfg["heading"])
    v = cfg["vh"] * np.array([math.cos(hd), math.sin(hd)])
    for k in range(n):
        s = k / (n - 1)
        tt = k / fps
        xy = x0 + v * tt
        # ground reference: mean DTM height in a 600 m disc under the camera (smooth AGL)
        ring = torch.tensor([[xy[0] + r * math.cos(a), xy[1] + r * math.sin(a)]
                             for r in (0, 150, 300) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)],
                            device=dev, dtype=torch.float32)
        href = float(ter.height(ring).max())
        agl = cfg["agl"][0] + (cfg["agl"][1] - cfg["agl"][0]) * s
        C = np.array([xy[0], xy[1], href + agl])
        on = math.radians(cfg["nadir"][0] + (cfg["nadir"][1] - cfg["nadir"][0]) * s)
        jit = math.radians(0.25)
        R = rot_from(hd, on, roll=jit * math.sin(2 * math.pi * 0.4 * tt),
                     pitch_j=jit * math.sin(2 * math.pi * 0.7 * tt + 1.0),
                     yaw_j=0.5 * jit * math.sin(2 * math.pi * 0.3 * tt + 2.0))
        xs.append(C)
        Rs.append(R)
    return xs, Rs


def render_frame(ter, K, W, H, C, R, sun, gain=None):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1).reshape(-1, 3)
    zc = dc[:, 2].copy()
    dwo = dc @ R.T
    norm = np.linalg.norm(dwo, axis=1)
    d = torch.from_numpy(dwo / norm[:, None]).float().to(dev)
    o = torch.from_numpy(np.broadcast_to(C, d.shape).copy()).float().to(dev)
    t = march(ter, o, d)
    hit = torch.isfinite(t)
    rad = torch.zeros(len(t), device=dev)
    idx = torch.nonzero(hit).squeeze(1)
    p = o[idx] + t[idx, None] * d[idx]
    # pixel footprint on the ground (m/pixel), including foreshortening
    vdotn0 = (-d[idx, 2]).clamp(min=0.05)
    fp = t[idx] / float(K[0, 0]) / vdotn0.sqrt()
    g = ter.grad(p[:, :2]) + detail_grad(p[:, :2], fp)
    nrm = torch.nn.functional.normalize(torch.cat([-g, torch.ones(len(g), 1, device=dev)], 1), dim=1)
    s = torch.tensor(sun, device=dev, dtype=torch.float32)
    mu0 = (nrm @ s).clamp(min=0)
    mu = (nrm * (-d[idx])).sum(1).clamp(min=1e-3)
    alpha = torch.rad2deg(torch.acos(((-d[idx]) @ s).clamp(-1, 1)))
    L = lunar_lambert_L(alpha)
    alb = albedo(p[:, :2], fp)
    refl = alb * (2 * L * mu0 / (mu0 + mu) + (1 - L) * mu0)
    sh = in_shadow(ter, p, s)
    refl = torch.where(sh, torch.zeros_like(refl), refl) + 0.0015 * alb  # faint secondary light
    rad[idx] = refl
    img = rad.view(H, W).cpu().numpy()
    depth = (t.cpu().numpy() / norm * zc).reshape(H, W).astype(np.float32)  # z-depth = range * cos
    depth[~np.isfinite(depth)] = np.inf
    return img, depth


def sensor(img, gain, rng, full_well=10000.0, read_dn=2.0, psf=0.7):
    x = cv2.GaussianBlur(img * gain, (0, 0), psf)              # [0,1+] DN fraction
    e = rng.poisson(np.clip(x, 0, 1.5) * full_well) / full_well
    dn = e * 255.0 + rng.normal(0, read_dn, img.shape)
    return np.clip(np.round(dn), 0, 255).astype(np.uint8)


def main(a):
    ter = Terrain()
    W, H = a.width, a.height
    f = (W / 2) / math.tan(math.radians(a.hfov / 2))
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
    el, az = math.radians(a.sun_el), math.radians(a.sun_az)
    sun = [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    cfg = TRAJ[a.traj]
    Cs, Rs = trajectory(ter, cfg, a.frames, a.fps)
    out = os.path.join(a.out, a.name)
    os.makedirs(out + "/img", exist_ok=True)
    os.makedirs(out + "/depth", exist_ok=True)
    rng = np.random.default_rng(a.seed)
    gain = None
    for k, (C, R) in enumerate(zip(Cs, Rs)):
        img, depth = render_frame(ter, K, W, H, C, R, sun)
        if gain is None:   # fixed exposure: median lit pixel of first frame -> 0.45 full scale
            lit = img[np.isfinite(depth) & (img > 0.003)]
            gain = 0.45 / float(np.median(lit))
        cv2.imwrite(f"{out}/img/{k:06d}.png", sensor(img, gain, rng))
        np.save(f"{out}/depth/{k:06d}.npy", depth)
        if k % 50 == 0:
            print(a.name, k, flush=True)
    gt = dict(K=K.tolist(), width=W, height=H, fps=a.fps, sun=sun, sun_el=a.sun_el, sun_az=a.sun_az,
              traj=a.traj, traj_cfg=cfg, exposure_gain=gain, dtm=DTM, crop=CROP,
              R_wc=[R.tolist() for R in Rs], C=[C.tolist() for C in Cs])
    with open(out + "/gt.json", "w") as fh:
        json.dump(gt, fh)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--traj", choices=list(TRAJ), required=True)
    ap.add_argument("--sun-el", type=float, default=15.0)
    ap.add_argument("--sun-az", type=float, default=200.0)
    ap.add_argument("--frames", type=int, default=450)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--hfov", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=P.RENDER)
    main(ap.parse_args())
