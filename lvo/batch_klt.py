"""Run the Experiment-A grid sequentially (resumable: skips finished runs)."""
from lvo import paths as P
import os
import subprocess
import sys

VIDEO = P.VIDEO
OUT = P.KLT
DETS = ["GFTT", "ORB", "SIFT", "AKAZE", "KAZE", "MSER", "SuperPoint", "XFeat"]
DEGS = ["lowlight", "glare", "bloom", "noise"]
SEVS = [0.25, 0.5, 0.75, 1.0]

jobs = []
for d in DETS:
    # primary protocol: N = 1000, periodic 5 Hz replenishment
    jobs.append((f"{d}_nom_periodic_n1000", ["--det", d, "--n", "1000", "--policy", "periodic"]))
    # non-replenished ablation (as in the previous version)
    jobs.append((f"{d}_nom_none_n1000", ["--det", d, "--n", "1000", "--policy", "none"]))
    # feature-budget sensitivity
    for n in (500, 2000):
        jobs.append((f"{d}_nom_periodic_n{n}", ["--det", d, "--n", str(n), "--policy", "periodic"]))
    # native/default operating point
    jobs.append((f"{d}_nom_periodic_native", ["--det", d, "--n", "1000", "--native", "--policy", "periodic"]))
for g in DEGS:
    for s in SEVS:
        for d in DETS:
            jobs.append((f"{d}_{g}{s}_periodic_n1000",
                         ["--det", d, "--n", "1000", "--policy", "periodic", "--deg", g, "--sev", str(s)]))

done = 0
for tag, extra in jobs:
    if os.path.exists(os.path.join(OUT, f"summary_{tag}.json")):
        done += 1
        continue
    cmd = [sys.executable, "-m", "lvo.run_klt", "--video", VIDEO, "--out", OUT, "--tag", tag] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    done += 1
    status = "ok" if r.returncode == 0 else "FAIL " + r.stderr[-400:]
    print(f"[{done}/{len(jobs)}] {tag} {status}", flush=True)
print("ALL DONE", flush=True)
