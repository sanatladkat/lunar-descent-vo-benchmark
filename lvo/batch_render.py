"""Render the ground-truth sequences (resumable)."""
from lvo import paths as P
import os, subprocess, sys
SEQS = [("obl_el15", "oblique", 15, 10), ("obl_el30", "oblique", 30, 10),
        ("ter_el15", "terminal", 15, 10), ("ter_el30", "terminal", 30, 10)]
for name, traj, el, az in SEQS:
    if os.path.exists(os.path.join(P.RENDER, name, "gt.json")):
        print(name, "exists", flush=True); continue
    r = subprocess.run([sys.executable, "-m", "lvo.render", "--name", name, "--traj", traj,
                        "--sun-el", str(el), "--sun-az", str(az), "--frames", "450"], capture_output=True, text=True)
    print(name, "ok" if r.returncode == 0 else "FAIL " + r.stderr[-600:], flush=True)
print("ALL DONE", flush=True)
