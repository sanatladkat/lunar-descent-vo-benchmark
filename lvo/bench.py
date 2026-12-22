"""Timing benchmark (Section 4.4): every configuration run alone on an idle machine,
three repeats, nominal imagery, first --frames frames of the NASA sequence.

Per-frame stage times come from run_klt / run_match (perf_counter, CUDA-synchronised,
model loading excluded).  The first frame is discarded as warm-up.

Architecture A (30 Hz schedule: KLT every frame, detection every 6th frame):
  per-frame total = t_klt + t_detect; deadline miss = total > 33.3 ms.
Architecture B: per pair, t_detect (+ second frame's detection, cached in the run) +
  t_match + t_verify.

    python -m lvo.bench            # run (resumable) and summarise
    python -m lvo.bench --summary  # summarise only
"""
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from lvo import paths as P

OUT = os.path.join(P.RESULTS, "timing")
FRAMES = 300
REPS = 3
DETS = ["GFTT", "ORB", "SIFT", "AKAZE", "KAZE", "MSER", "SuperPoint", "XFeat"]
PIPES = ["SIFT+NN", "ORB+NN", "AKAZE+NN", "SuperPoint+MNN", "SuperPoint+SuperGlue", "XFeat+MNN"]
LEARNED = ("SuperPoint", "XFeat")
PERIOD_MS = 1000.0 / 30.0


def jobs():
    for r in range(REPS):
        for d in DETS:
            for dev in (("cuda", "cpu") if d in LEARNED else ("cpu",)):
                yield ("klt", f"{d}_{dev}_r{r}", ["lvo.run_klt", "--video", P.VIDEO, "--det", d, "--n", "1000",
                                                   "--policy", "periodic", "--device", "cuda" if dev == "cuda" else "cpu"])
        for p in PIPES:
            dev_opts = ("cuda", "cpu") if p.split("+")[0] in LEARNED else ("cpu",)
            for dev in dev_opts:
                yield ("match", f"{p}_{dev}_r{r}", ["lvo.run_match", "--video", P.VIDEO, "--pipe", p, "--gap", "5",
                                                     "--device", "cuda" if dev == "cuda" else "cpu"])


def run():
    for kind, tag, cmd in jobs():
        out = os.path.join(OUT, kind)
        if os.path.exists(os.path.join(out, f"summary_{tag}.json")):
            continue
        r = subprocess.run([sys.executable, "-m"] + cmd + ["--max-frames", str(FRAMES), "--out", out, "--tag", tag],
                           capture_output=True, text=True)
        print(tag, "ok" if r.returncode == 0 else "FAIL " + r.stderr[-400:], flush=True)


def summarise():
    rows = []
    for kind, prefix in (("klt", "frames_"), ("match", "pairs_")):
        for f in sorted(glob.glob(os.path.join(OUT, kind, prefix + "*.csv"))):
            tag = os.path.basename(f)[len(prefix):-4]
            name, dev, rep = tag.rsplit("_", 2)
            d = pd.read_csv(f).iloc[1:]  # drop warm-up frame / pair
            if kind == "klt":
                tot = d.t_klt_ms.fillna(0) + d.t_detect_ms.fillna(0)
                stages = dict(detect=d.t_detect_ms[d.t_detect_ms > 0].median(), klt=d.t_klt_ms.median())
            else:
                tot = d.t_detect_ms.fillna(0) + d.t_match_ms.fillna(0) + d.t_verify_ms.fillna(0)
                stages = dict(detect=d.t_detect_ms.median(), match=d.t_match_ms.median(),
                              verify=d.t_verify_ms.median())
            rows.append(dict(arch=kind, method=name, device=dev, rep=rep, total_med=tot.median(),
                             total_p95=tot.quantile(0.95), miss=(tot > PERIOD_MS).mean(), **stages))
    if not rows:
        return
    r = pd.DataFrame(rows)
    # median over the three repeats of each per-run statistic
    s = r.drop(columns="rep").groupby(["arch", "method", "device"], sort=False).median().reset_index()
    s["n_reps"] = r.groupby(["arch", "method", "device"], sort=False).size().values
    os.makedirs(P.ANALYSIS, exist_ok=True)
    s.to_csv(os.path.join(P.ANALYSIS, "timing.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.round(2).to_string())


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        run()
    summarise()
