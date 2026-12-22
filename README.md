# Lunar descent visual front-end benchmark

Code for the experiments in

> *A Comparative Analysis of Feature Detection and Tracking Techniques for
> Visual Navigation in Low-Altitude Lunar Descent* (under review).

It compares eight feature detectors feeding one common KLT tracker
(Experiment A), six detector + matcher pipelines (Experiment B), and checks
whether image-only diagnostics predict true tracking and pose error on
rendered sequences with exact ground truth (Experiment C). Every method is
tested on nominal imagery and under four synthetic degradations (low
illumination, veiling glare, over-exposure with blooming, photon-limited
noise) at four severities.

Everything from the raw inputs to the paper's tables and figures is
produced by the code in this repository. The per-run outputs behind the
published numbers are archived with the release, so the tables and figures
can also be rebuilt without rerunning the experiments.

## Layout

```
lvo/
  core.py           frame source, degradation models, detectors, shared metrics
  run_klt.py        Experiment A: one detector + KLT on one video/sequence
  run_match.py      Experiment B: one detector + matcher pipeline
  render.py         ground-truth renderer (LROC NAC DTM, GPU ray marching)
  gt.py, eval_gt.py Experiment C: true tracking / pose error per frame
  reeval_gt.py      recompute Experiment C errors from saved track histories
  batch_*.py        the full experiment grids (resumable)
  stats.py          Experiments A/B statistics (block bootstrap, Holm)
  stats_gt.py       Experiment C correlations
  stats_extra.py    robustness classes, sensitivity runs, flow statistics
  bench.py          run-time benchmark (per-frame detection / tracking / matching cost)
  figs_results.py   result figures;  fig_samples.py  example-frame figures
  diag_gt.py, dtm_preview.py   diagnostics used while building the renderer
  paths.py          where data and results live (LVO_ROOT)
scripts/
  fetch_data.py     download public inputs and verify their checksums
  reproduce.py      run every stage in order
```

## Setup

Tested with Python 3.11 on Windows 11 with an NVIDIA RTX 3050 (8 GB),
CUDA 12.4. SuperPoint, SuperGlue and XFeat run on the GPU; everything else
runs on the CPU. Pass `--device cpu` to `run_klt` / `run_match` to run the
learned models on the CPU (slow).

```bash
python -m venv .venv && . .venv/bin/activate     # or conda
pip install -r requirements.txt                  # exact versions used
export LVO_ROOT=/path/to/workdir                 # default: D:\lunarvo
python scripts/fetch_data.py                     # ~1.3 GB, checks SHA-256
```

Results depend on the library versions (in particular OpenCV); use the
pinned versions to reproduce the published numbers exactly.

## Inputs

All inputs are public and are downloaded from their original sources by
`scripts/fetch_data.py`; none is redistributed here. See each source for its
terms of use.

| Input | Source | Used for |
|---|---|---|
| `scarp_1080p30_prores.mov` | NASA Scientific Visualization Studio, *Lee Lincoln Scarp at the Apollo 17 Landing Site* (2019), https://svs.gsfc.nasa.gov/4714 | Experiments A, B |
| `NAC_DTM_APOLLO17.TIF` | LROC NAC digital terrain model, Apollo 17 site, PDS release LROLRC_2001 | rendered ground-truth sequences (Experiment C) |
| SuperPoint and SuperGlue code + weights | https://github.com/magicleap/SuperGluePretrainedNetwork | SuperPoint detector, SuperGlue matcher (`outdoor` weights) |
| XFeat code + weights | https://github.com/verlab/accelerated_features | XFeat detector |

The SuperPoint/SuperGlue weights are under Magic Leap's own licence, which
restricts use to non-commercial research; check it before use. XFeat is
Apache-2.0.

## Running

```bash
python scripts/reproduce.py                 # everything
python scripts/reproduce.py render gt       # selected stages
```

Stages, in order: `render`, `klt`, `match`, `gt`, `stats`, `stats_gt`,
`figs`. Batch stages skip runs whose output already exists, so an
interrupted stage can be restarted. A single run can be started directly,
e.g.

```bash
python -m lvo.run_klt --video "$LVO_ROOT/data/scarp_1080p30_prores.mov" \
    --det SIFT --n 1000 --policy periodic --deg lowlight --sev 0.5 \
    --out out --tag SIFT_lowlight0.5
```

Degradation noise, rendering noise and bootstrap resampling use fixed seeds,
and detector outputs are sorted by (response, y, x) before the feature
budget is applied. OpenCV's robust estimators (RANSAC, MAGSAC) use their
internal default seeds. GPU inference for the learned models can differ in
the last digits between GPUs and driver versions. Timings depend on the
machine and are not reproducible in absolute terms.

## Outputs

Under `$LVO_ROOT/results/`:

| Folder | Contents |
|---|---|
| `klt/`, `match/`, `gt/` | per run: `frames_*.csv` (per-frame metrics), `tracks_*.csv` or `pairs_*.csv`, `summary_*.json` (configuration + aggregates); `gt/` also keeps `hist_*.npz` track histories |
| `analysis/` | `A_nominal.csv`, `A_pairwise.csv`, `A_robustness.csv`, `B_nominal.csv`, `B_robustness.csv`, `C_predictive.csv`, `C_match_agreement.csv` |
| `figs/` | `fig_survival`, `fig_timeseries`, `fig_robustness_klt`, `fig_robustness_match`, `fig_matching`, `fig_predictive`, `fig_gt_error`, `fig_degradations`, `fig_svs_frames`, `fig_gt_frames` (PDF + PNG) |

## Published results

The per-run outputs behind the numbers in the paper (`klt/`, `match/`,
`gt/`, `timing/`, `analysis/`, `figs/`) are attached to the
[v1.0.0 release](https://github.com/sanatladkat/lunar-descent-vo-benchmark/releases/tag/v1.0.0)
as `lvo_results_v1.0.0.zip` (about 820 MB). Unzip it into `$LVO_ROOT` and run

```bash
python scripts/reproduce.py stats stats_gt
python -m lvo.figs_results
```

to rebuild every table and result figure without rerunning the experiments
(the example-frame figures from `lvo.fig_samples` need the inputs from
`scripts/fetch_data.py`).

## Citation

See `CITATION.cff`. Citation details of the paper will be added on
publication.

## Licence and contact

Code: MIT (see `LICENSE`). Third-party models and data keep their own
licences (see *Inputs*).

Questions and issues: Sanat Ladkat, arsanatladkat@gmail.com, or open an
issue on the repository. Corresponding author of the paper: Dipti D. Patil,
dipti.patil@cumminscollege.in.
