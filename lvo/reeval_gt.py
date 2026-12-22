"""Recompute gt_*.csv from saved track histories with the current gt.py (no re-tracking)."""
from lvo import paths as P
import csv, glob, os, re, sys
import numpy as np
from lvo.gt import GT
from lvo.eval_gt import evaluate

GT_DIR = P.GT
ROOT = P.RENDER
pat = sys.argv[1] if len(sys.argv) > 1 else "*"
dry = "--dry" in sys.argv
cache = {}
for f in sorted(glob.glob(os.path.join(GT_DIR, f"gt_{pat}.csv"))):
    tag = os.path.basename(f)[3:-4]
    seq = re.match(r"(\w+?_el\d+)_", tag).group(1)
    h, fr = os.path.join(GT_DIR, f"hist_{tag}.npz"), os.path.join(GT_DIR, f"frames_{tag}.csv")
    if not (os.path.exists(h) and os.path.exists(fr)):
        print(tag, "missing history"); continue
    g = cache.setdefault(seq, GT(os.path.join(ROOT, seq)))
    rows = evaluate(g, h, fr)
    r = np.array([x["rot_err_g5"] for x in rows], float)
    print(f"{tag}: rot5 med={np.nanmedian(r):.3f} p90={np.nanpercentile(r, 90):.3f} frac>10deg={np.nanmean(r > 10):.3f}", flush=True)
    out = f + ".tmp" if dry else f
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
