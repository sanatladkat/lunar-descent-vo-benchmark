"""Data and results locations.

Everything lives under one root directory, set with the LVO_ROOT environment
variable (default: D:\\lunarvo, the machine the published results were run on):

    <root>/data/scarp_1080p30_prores.mov     NASA SVS 4714 video
    <root>/data/dtm/NAC_DTM_APOLLO17.TIF      LROC NAC DTM (Apollo 17)
    <root>/data/render/<seq>/                 rendered ground-truth sequences
    <root>/weights/                           third-party model code + weights
    <root>/results/{klt,match,gt,analysis,figs}
"""
import os

ROOT = os.environ.get("LVO_ROOT", r"D:\lunarvo")
DATA = os.path.join(ROOT, "data")
VIDEO = os.path.join(DATA, "scarp_1080p30_prores.mov")
DTM = os.path.join(DATA, "dtm", "NAC_DTM_APOLLO17.TIF")
RENDER = os.path.join(DATA, "render")
WEIGHTS = os.path.join(ROOT, "weights")
RESULTS = os.path.join(ROOT, "results")
KLT = os.path.join(RESULTS, "klt")
MATCH = os.path.join(RESULTS, "match")
GT = os.path.join(RESULTS, "gt")
ANALYSIS = os.path.join(RESULTS, "analysis")
FIGS = os.path.join(RESULTS, "figs")
