"""Run the Experiment-B grid sequentially (resumable)."""
from lvo import paths as P
import os
import subprocess
import sys

VIDEO = P.VIDEO
OUT = P.MATCH
PIPES = ["SIFT+NN", "ORB+NN", "AKAZE+NN", "SuperPoint+MNN", "SuperPoint+SuperGlue", "XFeat+MNN"]
DEGS = ["lowlight", "glare", "bloom", "noise"]
SEVS = [0.25, 0.5, 0.75, 1.0]

jobs = []
for p in PIPES:
    for gap in (1, 5, 10):
        jobs.append((f"{p}_nom_gap{gap}", ["--pipe", p, "--gap", str(gap)]))
for g in DEGS:
    for s in SEVS:
        for p in PIPES:
            # stride 3: every third pair; each degraded pair is matched to the same nominal pair (paired tests)
            jobs.append((f"{p}_{g}{s}_gap5", ["--pipe", p, "--gap", "5", "--stride", "3", "--deg", g, "--sev", str(s)]))

done = 0
for tag, extra in jobs:
    if os.path.exists(os.path.join(OUT, f"summary_{tag}.json")):
        done += 1
        continue
    cmd = [sys.executable, "-m", "lvo.run_match", "--video", VIDEO, "--out", OUT, "--tag", tag] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    done += 1
    status = "ok" if r.returncode == 0 else "FAIL " + r.stderr[-400:]
    print(f"[{done}/{len(jobs)}] {tag} {status}", flush=True)
print("ALL DONE", flush=True)
