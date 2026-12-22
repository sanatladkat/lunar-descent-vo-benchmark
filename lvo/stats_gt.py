"""Experiment C: do image-only diagnostics predict ground-truth errors?

Two levels:
  1. Within-run (temporal): per 30-frame segment, segment medians of each diagnostic vs each GT
     error; Spearman rho pooled over runs after removing each run's mean rank (partial out run
     identity), 95% CI from a cluster bootstrap over (sequence, segment) blocks.
  2. Between-configuration (ranking): one median per run (detector x condition x sequence);
     Spearman rho across runs within each sequence, averaged over sequences; CI by bootstrap
     over runs.  Answers: "does ranking front-ends by the diagnostic give the GT ranking?"
"""
from lvo import paths as P
import glob
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

GT_DIR = P.GT
OUT = P.ANALYSIS
DIAG = {"jitter_mc": "Jitter (motion-comp.)", "accel_raw": "Raw acceleration", "entropy": "Spatial entropy",
        "coverage": "Coverage", "cond8": "Conditioning κ8", "fb_precision": "FB consistency",
        "active": "Active tracks", "age_mean": "Mean track age"}
TRUTH = {"gt_err_med": "True track error", "drift_frac": "Drift fraction",
         "rot_err_g5": "Rot. err. (5 fr)", "tdir_err_g5": "t-dir err. (5 fr)",
         "rot_err_g15": "Rot. err. (15 fr)", "tdir_err_g15": "t-dir err. (15 fr)"}
SEG, B = 30, 2000
RNG = np.random.default_rng(0)


def load():
    rows = []
    for f in glob.glob(os.path.join(GT_DIR, "gt_*.csv")):
        m = re.match(r"gt_(\w+?_el\d+)_(\w+?)_(nom|[a-z]+[\d.]+)\.csv", os.path.basename(f))
        if not m:
            continue
        d = pd.read_csv(f)
        d["seq"], d["det"], d["cond"] = m.groups()
        d = d[d.frame >= SEG]                      # drop warm-up segment
        d["seg"] = d.frame // SEG
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def within(df):
    g = df.groupby(["seq", "det", "cond", "seg"]).median(numeric_only=True).reset_index()
    out = []
    for dk in DIAG:
        for tk in TRUTH:
            s = g[["seq", "det", "cond", "seg", dk, tk]].dropna()
            if len(s) < 20:
                continue
            # rank-transform, then centre within run (removes between-run differences)
            s = s.assign(rx=rankdata(s[dk]), ry=rankdata(s[tk]))
            s["rx"] -= s.groupby(["seq", "det", "cond"]).rx.transform("mean")
            s["ry"] -= s.groupby(["seq", "det", "cond"]).ry.transform("mean")
            rho = np.corrcoef(s.rx, s.ry)[0, 1]
            blocks = s.groupby(["seq", "seg"]).indices
            keys = list(blocks)
            bs = []
            for _ in range(B):
                idx = np.concatenate([blocks[keys[i]] for i in RNG.integers(0, len(keys), len(keys))])
                bs.append(np.corrcoef(s.rx.values[idx], s.ry.values[idx])[0, 1])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            out.append(dict(level="within-run", diagnostic=DIAG[dk], truth=TRUTH[tk], rho=rho, lo=lo, hi=hi,
                            n=len(s), n_blocks=len(keys)))
    return out


def between(df):
    r = df.groupby(["seq", "det", "cond"]).median(numeric_only=True).reset_index()
    out = []
    for dk in DIAG:
        for tk in TRUTH:
            s = r[["seq", dk, tk]].dropna()
            seqs = [q for q, x in s.groupby("seq") if len(x) >= 8]
            if not seqs:
                continue

            def stat(sub):
                return np.nanmean([spearmanr(x[dk], x[tk])[0] for q, x in sub.groupby("seq") if len(x) >= 8])
            rho = stat(s[s.seq.isin(seqs)])
            bs = []
            for _ in range(B):
                bs.append(stat(pd.concat([x.sample(len(x), replace=True, random_state=int(RNG.integers(1 << 31)))
                                          for q, x in s[s.seq.isin(seqs)].groupby("seq")])))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            out.append(dict(level="between-config", diagnostic=DIAG[dk], truth=TRUTH[tk], rho=rho, lo=lo, hi=hi,
                            n=len(s), n_blocks=len(seqs)))
    return out


def match_agreement():
    """GCR (held-out, no GT) vs true MMA per frame pair, per pipeline."""
    fs = glob.glob(os.path.join(GT_DIR, "pairs_*.csv"))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f).assign(run=os.path.basename(f)) for f in fs], ignore_index=True)
    out = []
    for a, b in (("gcr1", "mma1_gt"), ("gcr3", "mma3_gt"), ("sampson_med", "match_err_med_gt")):
        if a in d and b in d:
            s = d[[a, b]].dropna()
            out.append(dict(nogt=a, gt=b, rho=spearmanr(s[a], s[b])[0], n=len(s)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df = load()
    print("runs:", df.groupby(["seq", "det", "cond"]).ngroups, "sequences:", sorted(df.seq.unique()))
    res = pd.DataFrame(within(df) + between(df))
    res.to_csv(os.path.join(OUT, "C_predictive.csv"), index=False)
    pd.set_option("display.width", 200)
    for lvl, x in res.groupby("level"):
        print("\n==", lvl)
        print(x.pivot(index="diagnostic", columns="truth", values="rho").round(2))
    m = match_agreement()
    if m is not None:
        m.to_csv(os.path.join(OUT, "C_match_agreement.csv"), index=False)
        print("\n== GCR vs true MMA\n", m)
