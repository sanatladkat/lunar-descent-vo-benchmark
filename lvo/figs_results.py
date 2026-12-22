"""Results figures for the revised manuscript (regenerated from per-frame outputs).

Colour: one fixed categorical slot per detector (validated palette, light surface);
classical detectors drawn solid, learned detectors dashed (secondary encoding).
Heatmaps: diverging blue (better) <-> red (worse) with a grey midpoint.
"""
from lvo import paths as P
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

R = P.RESULTS
OUT = os.path.join(R, "figs")
DETS = ["GFTT", "ORB", "SIFT", "AKAZE", "KAZE", "MSER", "SuperPoint", "XFeat"]
COL = dict(zip(DETS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
LS = {d: ("--" if d in ("SuperPoint", "XFeat") else "-") for d in DETS}
PIPES = ["SIFT+NN", "ORB+NN", "AKAZE+NN", "SuperPoint+MNN", "SuperPoint+SuperGlue", "XFeat+MNN"]
DEGS = ["lowlight", "glare", "bloom", "noise"]
DEGN = {"lowlight": "Low illum.", "glare": "Glare", "bloom": "Bloom", "noise": "Noise"}
SEVS = [0.25, 0.5, 0.75, 1.0]
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"
HEAT_LIM = 50.0
DIV = LinearSegmentedColormap.from_list("bwr_v", ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#b3282a"])

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "axes.edgecolor": INK2,
                     "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.labelcolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", name)


def km(length, event):
    length, event = np.asarray(length), np.asarray(event)
    t = np.unique(length[event == 1])
    S, s = [], 1.0
    for ti in t:
        s *= 1 - np.sum((length == ti) & (event == 1)) / np.sum(length >= ti)
        S.append(s)
    return np.r_[0, t], np.r_[1.0, S]


def fig_survival():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, pol, title in zip(axs, ("periodic", "none"), ("(a) Periodic replenishment (5 Hz)", "(b) No replenishment")):
        for d in DETS:
            f = os.path.join(R, "klt", f"tracks_{d}_nom_{pol}_n1000.csv")
            if not os.path.exists(f):
                continue
            t = pd.read_csv(f)
            ev = (t["end"] != "end").astype(int).values          # 'end' = still alive at last frame (censored)
            x, S = km(t["length"].values, ev)
            ax.step(x, S, where="post", color=COL[d], ls=LS[d], lw=1.4, label=d)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Track length (frames)")
        ax.set_xlim(0, 300)
    axs[0].set_ylabel("Survival probability $S(L)$")
    axs[1].legend(ncol=2, fontsize=7, loc="upper right")
    save(fig, "fig_survival")


def roll(x, w=15):
    return pd.Series(x).rolling(w, center=True, min_periods=1).median().values


def fig_timeseries():
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True)
    for d in DETS:
        f = os.path.join(R, "klt", f"frames_{d}_nom_periodic_n1000.csv")
        if not os.path.exists(f):
            continue
        fr = pd.read_csv(f)
        for ax, m in zip(axs, ("active", "coverage", "jitter_mc")):
            ax.plot(fr.frame, roll(fr[m].values), color=COL[d], ls=LS[d], lw=1.1, label=d)
    for ax, lab in zip(axs, ("Active tracks", "Coverage", "Jitter (px/frame$^2$)")):
        ax.set_ylabel(lab)
    axs[2].set_yscale("log")
    axs[2].set_xlabel("Frame (NASA SVS sequence, 29.97 fps)")
    axs[0].legend(ncol=8, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.02), handlelength=1.8, columnspacing=1.0)
    fig.align_ylabels(axs)
    save(fig, "fig_timeseries")


def heat(ax, df, units, metric, worse_if_up, title):
    cols = [(g, s) for g in DEGS for s in SEVS]
    M = np.full((len(units), len(cols)), np.nan)
    T = [["" for _ in cols] for _ in units]
    for i, u in enumerate(units):
        for j, (g, s) in enumerate(cols):
            r = df[(df.unit == u) & (df.degradation == g) & (df.severity == s) & (df.metric == metric)]
            if len(r):
                r = r.iloc[0]
                M[i, j] = r.rel * (1 if worse_if_up else -1)
                mark = {"equivalent": "≈", "inconclusive": "?"}.get(r["class"], "")
                T[i][j] = f"{r.rel:+.0f}{mark}"
    lim = HEAT_LIM
    im = ax.imshow(np.clip(M, -lim, lim), cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(len(units)):
        for j in range(len(cols)):
            if T[i][j]:
                v = abs(M[i, j]) / lim
                ax.text(j, i, T[i][j], ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else INK)
    ax.set_yticks(range(len(units)), units)
    ax.set_xticks(range(len(cols)), [f"{s:g}" for g, s in cols], fontsize=6.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for k, g in enumerate(DEGS):
        ax.text(k * 4 + 1.5, -0.75, DEGN[g], ha="center", fontsize=7.5, color=INK)
        if k:
            ax.axvline(k * 4 - 0.5, color="white", lw=2)
    ax.grid(False)
    ax.set_title(title, loc="left", pad=16)
    return im


def fig_robustness():
    A = os.path.join(R, "analysis", "A_robustness.csv")
    B = os.path.join(R, "analysis", "B_robustness.csv")
    if os.path.exists(A) and os.path.getsize(A) > 10:
        a = pd.read_csv(A)
        fig, axs = plt.subplots(4, 1, figsize=(7.2, 10.0))
        specs = [("active", False, "(a) Active tracks"), ("loss_rate", True, "(b) Track loss rate"),
                 ("jitter_mc", True, "(c) Motion-compensated jitter"), ("entropy", False, "(d) Spatial entropy")]
        for ax, (m, up, t) in zip(axs.flat, specs):
            im = heat(ax, a, DETS, m, up, t)
        fig.subplots_adjust(hspace=0.45)
        cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.025, pad=0.04, aspect=40,
                          label="Change vs. nominal (%), coloured by effect: red = worse, blue = better (scale clipped at ±50%)")
        cb.outline.set_visible(False)
        fig.text(0.0, 0.035, "Cell text: relative change of the metric vs. paired nominal frames (%). "
                 "≈ equivalent within ±10% (95% CI); ? inconclusive.", fontsize=6.5, color=INK2)
        save(fig, "fig_robustness_klt")
    if os.path.exists(B) and os.path.getsize(B) > 10:
        b = pd.read_csv(B)
        fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6))
        fig.subplots_adjust(hspace=0.5)
        for ax, (m, up, t) in zip(axs, [("matches", False, "(a) Putative matches"), ("gcr1", False, "(b) GCR@1 px")]):
            im = heat(ax, b, PIPES, m, up, t)
        fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.05, pad=0.12, aspect=40,
                     label="Change vs. nominal (%): red = worse, blue = better (clipped at ±50%)").outline.set_visible(False)
        save(fig, "fig_robustness_match")


def fig_predictive():
    f = os.path.join(R, "analysis", "C_predictive.csv")
    if not os.path.exists(f):
        return
    c = pd.read_csv(f)
    truths = ["True track error", "Drift fraction", "Rot. err. (5 fr)", "t-dir err. (5 fr)", "Rot. err. (15 fr)", "t-dir err. (15 fr)"]
    diags = ["Jitter (motion-comp.)", "Raw acceleration", "Spatial entropy", "Coverage", "Conditioning κ8",
             "FB consistency", "Active tracks", "Mean track age"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, lvl, t in zip(axs, ("within-run", "between-config"), ("(a) Within run (30-frame segments)", "(b) Between configurations")):
        x = c[c.level == lvl]
        M = np.full((len(diags), len(truths)), np.nan)
        for i, dg in enumerate(diags):
            for j, tr in enumerate(truths):
                r = x[(x.diagnostic == dg) & (x.truth == tr)]
                if len(r) and np.isfinite(r.iloc[0].rho):
                    r = r.iloc[0]
                    M[i, j] = r.rho
                    sig = (r.lo > 0) or (r.hi < 0)
                    ax.text(j, i, f"{r.rho:.2f}", ha="center", va="center", fontsize=6,
                            fontweight="bold" if sig else "normal", color="white" if abs(r.rho) > 0.6 else INK)
        im = ax.imshow(M, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(truths)), truths, rotation=35, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(diags)), diags)
        ax.grid(False)
        ax.set_title(t, loc="left")
    fig.colorbar(im, ax=axs, shrink=0.8, label="Spearman ρ").outline.set_visible(False)
    for ax in axs:
        for i in range(len(diags)):
            for j in range(len(truths)):
                if not np.isfinite(M[i, j]) and ax is axs[1]:
                    pass
    fig.text(0.0, -0.22, "Bold: 95% bootstrap CI excludes zero. All error measures: larger = worse. "
             "Blank: metric nearly constant across configurations (rank correlation undefined).", fontsize=6.5, color=INK2)
    save(fig, "fig_predictive")


def fig_matching():
    rows = []
    for p in PIPES:
        for g in (1, 5, 10):
            f = os.path.join(R, "match", f"pairs_{p}_nom_gap{g}.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                rows.append((p, g, d["gcr1"].dropna().values, d["sampson_med"].dropna().values))
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    pal = {1: "#84b9f3", 5: "#257de0", 10: "#0f4a96"}
    for ax, k, lab in zip(axs, (2, 3), ("GCR@1 px (held-out)", "Median Sampson distance (px)")):
        for p_i, p in enumerate(PIPES):
            for g_i, g in enumerate((1, 5, 10)):
                v = [r[k] for r in rows if r[0] == p and r[1] == g]
                if not v or not len(v[0]):
                    continue
                bp = ax.boxplot(v[0], positions=[p_i + (g_i - 1) * 0.27], widths=0.22, patch_artist=True,
                                showfliers=False, medianprops=dict(color="white", lw=1.2))
                for b in bp["boxes"]:
                    b.set(facecolor=pal[g], edgecolor=pal[g])
                for w in bp["whiskers"] + bp["caps"]:
                    w.set(color=pal[g])
        ax.set_xticks(range(len(PIPES)), [p.replace("SuperPoint", "SP").replace("SuperGlue", "SG") for p in PIPES],
                      rotation=25, ha="right")
        ax.set_ylabel(lab)
    axs[1].set_yscale("log")
    for g in (1, 5, 10):
        axs[0].plot([], [], "s", color=pal[g], label=f"gap {g}")
    axs[0].legend(loc="lower left", fontsize=7)
    save(fig, "fig_matching")


def fig_gt_error():
    fs = glob.glob(os.path.join(R, "gt", "gt_*_nom.csv"))
    if not fs:
        return
    rows = []
    for f in fs:
        b = os.path.basename(f)[3:-8]
        seq, det = b.rsplit("_", 1)[0], b.rsplit("_", 1)[1]
        d = pd.read_csv(f)
        rows.append((seq, det, d.gt_err_med.dropna().values, d.rot_err_g5.dropna().values))
    seqs = sorted({r[0] for r in rows})
    mk = ["o", "s", "^", "D"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, k, lab in zip(axs, (2, 3), ("True tracking error (px)", "Rotation error, 5-frame baseline (deg)")):
        for i, d in enumerate(DETS):
            for j, s in enumerate(seqs):
                v = [r[k] for r in rows if r[0] == s and r[1] == d]
                if v and len(v[0]):
                    off = (j - (len(seqs) - 1) / 2) * 0.18
                    ax.plot(i + off, np.median(v[0]), mk[j % 4], ms=3.5, color=COL[d])
                    q1, q3 = np.percentile(v[0], [25, 75])
                    ax.plot([i + off] * 2, [q1, q3], color=COL[d], lw=1)
        ax.set_xticks(range(len(DETS)), DETS, rotation=30, ha="right")
        ax.set_ylabel(lab)
    axs[1].set_yscale("log")
    hs = [plt.Line2D([], [], ls="", marker=mk[j % 4], ms=4, color=INK2, label=s) for j, s in enumerate(seqs)]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(seqs), frameon=False,
               fontsize=7, title="Rendered sequence (marker shape, left to right within each detector)", title_fontsize=7)
    fig.text(0.0, -0.2, "Median and IQR over frames. Rotation axis logarithmic.", fontsize=6.5, color=INK2)
    save(fig, "fig_gt_error")


if __name__ == "__main__":
    for fn in (fig_survival, fig_timeseries, fig_robustness, fig_predictive, fig_matching, fig_gt_error):
        try:
            fn()
        except Exception as e:  # keep going: partial results early on
            print(fn.__name__, "FAILED:", repr(e))
