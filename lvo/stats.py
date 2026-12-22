"""Statistical analysis for Experiments A, B (and C helpers).

Design
------
* The statistical unit is the FRAME (Exp. A) or FRAME PAIR (Exp. B); all algorithms and
  all degradation conditions are evaluated on the same frames, so comparisons are PAIRED.
* Temporal dependence: inference uses a moving-block bootstrap (block length b = 30 frames,
  ~1 s; sensitivity b = 60) on the paired per-frame differences.  We also report the
  lag-1 autocorrelation and the effective sample size n_eff = n (1 - rho1) / (1 + rho1).
* Effect size: relative change of the mean, Delta% = mean(d) / mean(nominal) x 100, with a
  95 % percentile block-bootstrap CI.  Practical margin: +-10 %.
    - "degraded/improved": CI entirely outside the margin on one side,
    - "equivalent": CI entirely inside (-10 %, +10 %),
    - "inconclusive": otherwise.
* Multiplicity: two-sided bootstrap p-values, Holm correction over the full family of
  (metric x algorithm x degradation x severity) tests of an experiment.
* Track length: Kaplan-Meier estimator with right-censoring at the last frame;
  we report the KM median and the restricted mean survival time (RMST, tau = 300 frames).
"""
from __future__ import annotations

from lvo import paths as P
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(12345)
B = 4000
MARGIN = 10.0


def lag1(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.std(x) == 0:
        return np.nan
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def n_eff(x):
    r = lag1(x)
    n = np.isfinite(np.asarray(x, float)).sum()
    if not np.isfinite(r):
        return float(n)
    r = max(min(r, 0.99), -0.99)
    return float(n * (1 - r) / (1 + r))


def block_boot_idx(n, b, B=B, rng=RNG):
    nb = int(np.ceil(n / b))
    starts = rng.integers(0, max(1, n - b + 1), size=(B, nb))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(B, -1)[:, :n]
    return idx


def paired_rel_change(nom, deg, b=30):
    """Relative change of the mean (deg vs nom) with block-bootstrap CI and p-value."""
    nom = np.asarray(nom, float)
    deg = np.asarray(deg, float)
    m = np.isfinite(nom) & np.isfinite(deg)
    nom, deg = nom[m], deg[m]
    n = len(nom)
    if n < 2 * b or np.mean(nom) == 0:
        return dict(n=n, rel=np.nan, lo=np.nan, hi=np.nan, p=np.nan, abs=np.nan, abs_lo=np.nan, abs_hi=np.nan,
                    rho1=np.nan, n_eff=np.nan)
    d = deg - nom
    idx = block_boot_idx(n, b)
    md = d[idx].mean(1)
    mn = nom[idx].mean(1)
    rel = 100 * md / mn
    # two-sided p-value from the block-bootstrap standard error (normal approximation);
    # a replicate-counting p-value cannot go below 1/B and would make Holm vacuous
    se = float(np.std(md, ddof=1))
    p = float(2 * stats.norm.sf(abs(d.mean()) / se)) if se > 0 else (0.0 if d.mean() != 0 else 1.0)
    return dict(n=n, rel=float(100 * d.mean() / nom.mean()), lo=float(np.percentile(rel, 2.5)),
                hi=float(np.percentile(rel, 97.5)), p=float(min(p, 1.0)), abs=float(d.mean()),
                abs_lo=float(np.percentile(md, 2.5)), abs_hi=float(np.percentile(md, 97.5)),
                rho1=lag1(d), n_eff=n_eff(d))


def classify(lo, hi, margin=MARGIN):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    if lo > -margin and hi < margin:
        return "equivalent"
    if hi < -margin:
        return "decrease"
    if lo > margin:
        return "increase"
    return "inconclusive"


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pv[i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


def kaplan_meier(length, event):
    """KM survival S(L) for track lengths with event=1 (terminated) / 0 (censored)."""
    length = np.asarray(length, int)
    event = np.asarray(event, int)
    times = np.unique(length[event == 1])
    S, s = [], 1.0
    for t in times:
        at_risk = np.sum(length >= t)
        d = np.sum((length == t) & (event == 1))
        s *= 1 - d / at_risk
        S.append(s)
    return times, np.array(S)


def km_summary(length, event, tau=300):
    t, S = kaplan_meier(length, event)
    med = float(t[np.argmax(S <= 0.5)]) if (S <= 0.5).any() else np.nan
    # RMST: integral of S from 0 to tau
    grid = np.arange(0, tau + 1)
    Sg = np.ones_like(grid, float)
    for ti, si in zip(t, S):
        Sg[grid >= ti] = si
    return med, float(Sg.sum())


def iqr_str(x, fmt="{:.3f}"):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "--"
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return (fmt + " [" + fmt + ", " + fmt + "]").format(q2, q1, q3)


# ------------------------------------------------------------------ Exp A
DETS = ["GFTT", "ORB", "SIFT", "AKAZE", "KAZE", "MSER", "SuperPoint", "XFeat"]
DEGS = ["lowlight", "glare", "bloom", "noise"]
SEVS = [0.25, 0.5, 0.75, 1.0]


def load_klt(root, tag):
    f = os.path.join(root, f"frames_{tag}.csv")
    t = os.path.join(root, f"tracks_{tag}.csv")
    if not os.path.exists(f):
        return None, None
    fr = pd.read_csv(f)
    fr["loss_rate"] = (fr["lost"] + fr["fb_fail"]) / fr["attempted"].replace(0, np.nan)
    return fr, pd.read_csv(t)


def table_klt_nominal(root, out):
    rows = []
    for d in DETS:
        for pol in ("periodic", "none"):
            fr, tr = load_klt(root, f"{d}_nom_{pol}_n1000")
            if fr is None:
                continue
            med, rmst = km_summary(tr["length"], (tr["end"] != "censored").astype(int))
            s = json.load(open(os.path.join(root, f"summary_{d}_nom_{pol}_n1000.json")))
            rows.append(dict(detector=d, policy=pol, tracks=len(tr), km_median=med, rmst300=rmst,
                             mean_len_uncensored=float(tr.loc[tr["end"] != "censored", "length"].mean()),
                             max_len=int(tr["length"].max()),
                             active=iqr_str(fr["active"], "{:.0f}"),
                             loss_rate=iqr_str(100 * fr["loss_rate"], "{:.2f}"),
                             fb_precision=iqr_str(fr["fb_precision"], "{:.4f}"),
                             jitter_mc=iqr_str(fr["jitter_mc"], "{:.3f}"),
                             accel_raw=iqr_str(fr["accel_raw"], "{:.3f}"),
                             legacy_jitter=s.get("legacy_jitter_mean"),
                             entropy=iqr_str(fr["entropy"], "{:.3f}"),
                             coverage=iqr_str(fr["coverage"], "{:.3f}"),
                             cond8=iqr_str(fr["cond8"], "{:.2f}"),
                             end_reasons=s.get("end_reasons")))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "A_nominal.csv"), index=False)
    return df


def pairwise_nominal(root, out, metrics=("jitter_mc", "entropy", "cond8", "loss_rate", "fb_precision")):
    data = {}
    for d in DETS:
        fr, _ = load_klt(root, f"{d}_nom_periodic_n1000")
        if fr is not None:
            data[d] = fr.set_index("frame")
    res = []
    for m in metrics:
        dets = [d for d in DETS if d in data]
        M = pd.concat([data[d][m].rename(d) for d in dets], axis=1).dropna()
        if len(M) > 10 and len(dets) > 2:
            fstat, fp = stats.friedmanchisquare(*[M[d].values for d in dets])
            res.append(dict(metric=m, test="Friedman", a="all", b="", stat=fstat, p=fp, n=len(M), n_eff=np.nan))
        for i, a in enumerate(dets):
            for b_ in dets[i + 1:]:
                r = paired_rel_change(M[a].values, M[b_].values)
                res.append(dict(metric=m, test="paired block-bootstrap", a=a, b=b_, stat=r["rel"], lo=r["lo"],
                                hi=r["hi"], p=r["p"], n=r["n"], n_eff=r["n_eff"]))
    df = pd.DataFrame(res)
    mask = df["test"] != "Friedman"
    df.loc[mask, "p_holm"] = holm(df.loc[mask, "p"].values)
    df.to_csv(os.path.join(out, "A_pairwise.csv"), index=False)
    return df


def robustness(root, out, kind="klt"):
    rows = []
    if kind == "klt":
        metrics = ("loss_rate", "active", "entropy", "jitter_mc", "cond8")
        units = DETS
        nomtag = lambda u: f"{u}_nom_periodic_n1000"
        degtag = lambda u, g, s: f"{u}_{g}{s}_periodic_n1000"
        loader = lambda tag: load_klt(root, tag)[0]
        key = "frame"
    else:
        metrics = ("matches", "match_ratio", "gcr1", "sampson_med")
        units = ["SIFT+NN", "ORB+NN", "AKAZE+NN", "SuperPoint+MNN", "SuperPoint+SuperGlue", "XFeat+MNN"]
        nomtag = lambda u: f"{u}_nom_gap5"
        degtag = lambda u, g, s: f"{u}_{g}{s}_gap5"
        loader = lambda tag: (pd.read_csv(os.path.join(root, f"pairs_{tag}.csv"))
                              if os.path.exists(os.path.join(root, f"pairs_{tag}.csv")) else None)
        key = "frame"
    for u in units:
        nom = loader(nomtag(u))
        if nom is None:
            continue
        nom = nom.set_index(key)
        for g in DEGS:
            for s in SEVS:
                dg = loader(degtag(u, g, s))
                if dg is None:
                    continue
                dg = dg.set_index(key)
                common = nom.index.intersection(dg.index)
                for m in metrics:
                    r = paired_rel_change(nom.loc[common, m].values, dg.loc[common, m].values)
                    r2 = paired_rel_change(nom.loc[common, m].values, dg.loc[common, m].values, b=60)
                    rows.append(dict(unit=u, degradation=g, severity=s, metric=m, nominal_mean=float(nom.loc[common, m].mean()),
                                     **r, lo_b60=r2["lo"], hi_b60=r2["hi"]))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p"].values)
        df["class"] = [classify(a, b) for a, b in zip(df["lo"], df["hi"])]
    df.to_csv(os.path.join(out, f"{'A' if kind == 'klt' else 'B'}_robustness.csv"), index=False)
    return df


def table_match_nominal(root, out):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "pairs_*_nom_gap*.csv"))):
        tag = os.path.basename(f)[6:-4]
        pipe, _, gap = tag.rpartition("_nom_gap")
        p = pd.read_csv(f)
        rows.append(dict(pipeline=pipe, gap=int(gap), pairs=len(p),
                         kp=iqr_str(p["kp0"], "{:.0f}"), matches=iqr_str(p["matches"], "{:.0f}"),
                         match_ratio=iqr_str(p["match_ratio"], "{:.3f}"),
                         gcr1=iqr_str(p["gcr1"], "{:.3f}"), gcr3=iqr_str(p["gcr3"], "{:.3f}"),
                         sampson_med=iqr_str(p["sampson_med"], "{:.3f}"),
                         insample_inlier=iqr_str(p["insample_inlier"], "{:.3f}"),
                         fail_frac=float(np.mean(p["matches"] < 16)),
                         fallback_frac=float(np.nanmean(p["verify_fallback"])) if "verify_fallback" in p else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "B_nominal.csv"), index=False)
    return df


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else P.RESULTS
    out = os.path.join(base, "analysis")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(table_klt_nominal(os.path.join(base, "klt"), out).to_string())
    pairwise_nominal(os.path.join(base, "klt"), out)
    ra = robustness(os.path.join(base, "klt"), out, "klt")
    print(table_match_nominal(os.path.join(base, "match"), out).to_string())
    rb = robustness(os.path.join(base, "match"), out, "match")
    for name, df in (("A", ra), ("B", rb)):
        if len(df):
            print(name, df.groupby(["metric", "class"]).size().unstack(fill_value=0))
