"""Rebuild every result, table and figure from the public inputs.

    python scripts/fetch_data.py
    python scripts/reproduce.py              # all stages
    python scripts/reproduce.py figs         # one stage (see STAGES)

Every batch stage is resumable: a run whose output already exists is skipped,
so an interrupted stage can simply be started again.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = [
    ("render", ["lvo.batch_render"]),   # ground-truth sequences from the DTM
    ("klt", ["lvo.batch_klt"]),         # Experiment A
    ("match", ["lvo.batch_match"]),     # Experiment B
    ("gt", ["lvo.batch_gt"]),           # Experiment C (needs render)
    ("stats", ["lvo.stats", "lvo.stats_extra"]),  # tables, bootstrap, Holm
    ("stats_gt", ["lvo.stats_gt"]),     # Experiment C correlations
    ("figs", ["lvo.figs_results", "lvo.fig_samples"]),
    ("timing", ["lvo.bench"]),          # run alone on an idle machine
]

want = sys.argv[1:] or [s for s, _ in STAGES]
for stage, mods in STAGES:
    if stage not in want:
        continue
    for m in mods:
        print(f"== {stage}: python -m {m}", flush=True)
        # UTF-8 output: some labels contain Greek letters, which the Windows console code page cannot encode
        r = subprocess.run([sys.executable, "-u", "-m", m], cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            sys.exit(f"stage {stage} failed ({m}, exit {r.returncode})")
print("done")
