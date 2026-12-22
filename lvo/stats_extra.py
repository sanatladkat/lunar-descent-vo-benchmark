"""Supplementary numbers quoted in the text.

* A_sensitivity.csv: Architecture A at feature budgets 500 / 1000 / 2000, at each detector's
  native operating point, and without replenishment (KM median, RMST, active tracks,
  motion-compensated jitter, spatial entropy, coverage, kappa_8; medians over frames).
* flows.csv: median KLT flow (px/frame, GFTT nominal run) with 10th-90th percentiles for the
  NASA SVS sequence and each rendered sequence; true tracking error after one KLT step
  (frame 1, median over detectors) for each rendered sequence.
"""
import json
import os

import numpy as np
import pandas as pd

from lvo import paths as P
from lvo.stats import DETS, km_summary, load_klt


def sensitivity():
    rows = []
    for d in DETS:
        for cfg in ("periodic_n500", "periodic_n1000", "periodic_n2000", "periodic_native", "none_n1000"):
            tag = f"{d}_nom_{cfg}"
            fr, tr = load_klt(P.KLT, tag)
            if fr is None:
                continue
            s = json.load(open(os.path.join(P.KLT, f"summary_{tag}.json")))
            med, rmst = km_summary(tr["length"], (tr["end"] != "censored").astype(int))
            rows.append(dict(detector=d, config=cfg, budget=s["config"]["n"], km_median=med, rmst300=rmst,
                             active=fr["active"].median(), jitter_mc=fr["jitter_mc"].median(),
                             entropy=fr["entropy"].median(), coverage=fr["coverage"].median(),
                             cond8=fr["cond8"].median(), t_detect_ms=s.get("t_detect_ms_median")))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(P.ANALYSIS, "A_sensitivity.csv"), index=False)
    return df


def flows():
    rows = []
    f = pd.read_csv(os.path.join(P.KLT, "frames_GFTT_nom_periodic_n1000.csv")).iloc[1:]
    q = np.nanpercentile(f["flow_median"], [10, 50, 90])
    rows.append(dict(sequence="svs", flow_p10=q[0], flow_med=q[1], flow_p90=q[2], err_step1=np.nan))
    for seq in ("obl_el15", "obl_el30", "ter_el15", "ter_el30"):
        f = pd.read_csv(os.path.join(P.GT, f"frames_{seq}_GFTT_nom.csv")).iloc[1:]
        q = np.nanpercentile(f["flow_median"], [10, 50, 90])
        e1 = []
        for d in DETS:
            g = os.path.join(P.GT, f"gt_{seq}_{d}_nom.csv")
            if os.path.exists(g):
                gg = pd.read_csv(g)
                v = gg.loc[gg["frame"] == 1, "gt_err_med"]
                if len(v):
                    e1.append(float(v.iloc[0]))
        rows.append(dict(sequence=seq, flow_p10=q[0], flow_med=q[1], flow_p90=q[2],
                         err_step1=float(np.median(e1)) if e1 else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(P.ANALYSIS, "flows.csv"), index=False)
    return df


if __name__ == "__main__":
    os.makedirs(P.ANALYSIS, exist_ok=True)
    pd.set_option("display.width", 200)
    print(sensitivity().round(3).to_string())
    print(flows().round(3).to_string())
