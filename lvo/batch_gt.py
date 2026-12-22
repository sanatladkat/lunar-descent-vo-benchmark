"""Experiment C batch: waits for each rendered sequence, then runs GT evaluations (resumable)."""
from lvo import paths as P
import os
import subprocess
import sys
import time

SEQS = ["obl_el15", "obl_el30", "ter_el15", "ter_el30"]
ROOT = P.RENDER
OUT = P.GT
CONDS = [(None, 0.0)] + [(g, s) for g in ("lowlight", "glare", "bloom", "noise") for s in (0.5, 1.0)]
PIPES = ["SIFT+NN", "ORB+NN", "AKAZE+NN", "SuperPoint+MNN", "SuperPoint+SuperGlue", "XFeat+MNN"]

for seq in SEQS:
    d = os.path.join(ROOT, seq)
    while not os.path.exists(os.path.join(d, "gt.json")):
        time.sleep(60)
    for g, s in CONDS:
        cmd = [sys.executable, "-m", "lvo.eval_gt", "--seq", d, "--out", OUT]
        if g:
            cmd += ["--deg", g, "--sev", str(s)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(seq, g, s, "\n" + r.stdout.strip() if r.returncode == 0 else "FAIL " + r.stderr[-500:], flush=True)
    for p in PIPES:
        for g, s in [(None, 0.0), ("lowlight", 1.0), ("glare", 1.0), ("bloom", 1.0), ("noise", 1.0)]:
            cond = f"{g}{s}" if g else "nom"
            tag = f"{seq}_{p}_{cond}"
            if os.path.exists(os.path.join(OUT, f"summary_{tag}.json")):
                continue
            cmd = [sys.executable, "-m", "lvo.run_match", "--video", os.path.join(d, "img"), "--pipe", p,
                   "--gap", "5", "--gt-dir", d, "--out", OUT, "--tag", tag]
            if g:
                cmd += ["--deg", g, "--sev", str(s)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            print(tag, "ok" if r.returncode == 0 else "FAIL " + r.stderr[-500:], flush=True)
print("ALL DONE", flush=True)
