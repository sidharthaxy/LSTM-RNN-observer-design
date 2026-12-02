#!/usr/bin/env python3
"""
Velocity noise, lag, bias and position tracking on the rig recordings (README §12.5.4: "Velocity
noise against the rig's filter", "Lag, bias and noise on the rig", "Position tracking on the rig").

Every recording of data/rig/ (14 runs: 10 identification, 4 held-out) is replayed through
    the dirty derivative s/(tau s + 1), tau = 0.02 s (the rig's own filter) and 0.05 s,
    forward Euler at 1 kHz on the encoder signals, and
    observers A-E with the rig settings of experiments/run_rig_evaluation.py, seed 0.

Noise (the five runs free swing trial 1, two-tone trial 2, fading trial 1, held-out square, chirp):
    "above 10 Hz": RMS of the velocity ESTIMATE after a zero-phase 4th-order Butterworth high-pass at
    10 Hz (filtfilt), over the run from 0.1 s; chattering ratio (§4.2): total variation of the estimate
    over that of the zero-phase reference, from 0.1 s.
Lag, bias, tracking (every run, second half):
    total RMS error against the reference, split with a zero-phase 4th-order Butterworth low-pass at
    10 Hz into a part below and above 10 Hz; gain (slope of the estimate regressed on the reference);
    lag (cross-correlation peak within +-200 ms); position tracking y - x_hat_1.

Each observer is scored both "as published" and "aligned" (experiments/analysis_common.py).

Usage:   python experiments/run_rig_noise_lag_tracking.py [--workers 8]     (about 10 min on 8 cores)
Outputs: results/rig_noise_lag_tracking/{runs.csv, summary.txt}
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import filtfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from analysis_common import HI_A, HI_B, TIMINGS, dirty, error_split, replay, rig_observer, rms, run_type, timed  # noqa: E402
from src.rig.rig_data import as_dataset, load_folder  # noqa: E402

DATA = ROOT / "data" / "rig"
OUT = ROOT / "results" / "rig_noise_lag_tracking"
ESTIMATORS = ("dirty tau=0.02", "dirty tau=0.05", "A", "B", "C", "D", "E")
NOISE_RUNS = ("run2_freeswing_trial1", "run4_twotone_trial2", "run5_fading_trial1", "run6_heldout_square", "run6_heldout_chirp")
LABEL = {"dirty tau=0.02": "Dirty derivative, tau = 0.02 s", "dirty tau=0.05": "Dirty derivative, tau = 0.05 s"}


def job(args: Tuple[str, str]) -> Dict[str, Any]:
    run_name, model = args
    t0 = time.time()
    meta, runs = load_folder(DATA)
    d = as_dataset(next(r for r in runs if r.name == run_name))
    if model.startswith("dirty"):
        tau = float(model.split("=")[1])
        vel = np.column_stack([dirty(d.meas[:, 0], tau), dirty(d.meas[:, 1], tau)])
        versions = {"as published": (vel, None)}            # no lead: needs no alignment
    else:
        est, blow = replay(rig_observer(model, d, meta), d.meas, d.u)
        versions = {k: (v[:, [1, 3]], v[:, [0, 2]]) for k, v in timed(est).items()}
    t = d.t
    half = t >= 0.5 * t[-1]
    from_01 = t >= 0.1
    row: Dict[str, Any] = {"run": run_name, "type": run_type(run_name), "model": model}
    for timing, (vel, pos) in versions.items():
        p = f"{timing}: "
        for j, ch in ((1, "th"), (0, "x")):
            s = error_split(vel[:, j], d.velocities[:, j], half)
            for k, v in s.items():
                row[f"{p}{ch} {k}"] = v
            ok = from_01 & np.isfinite(vel[:, j])
            e = vel[ok, j]
            row[f"{p}{ch} noise >10Hz"] = float(np.std(filtfilt(HI_B, HI_A, e)))
            row[f"{p}{ch} chatter ratio"] = float(np.abs(np.diff(e)).sum() / np.abs(np.diff(d.velocities[ok, j])).sum())
            if pos is not None:
                row[f"{p}{ch} tracking y-xhat"] = rms((d.meas[:, j] - pos[:, j])[half])
    row["seconds"] = time.time() - t0
    return row


def table(df: pd.DataFrame, col: str, models, types, scale=1e3, fmt="{:.1f}") -> str:
    t = df[df.model.isin(models)].pivot_table(index="model", columns="type", values=col, aggfunc="median").reindex(index=models, columns=types) * scale
    lines = ["".ljust(32) + "".join(c.rjust(12) for c in types)]
    for m in models:
        lines.append(LABEL.get(m, m).ljust(32) + "".join(("-" if pd.isna(v) else fmt.format(v)).rjust(12) for v in t.loc[m]))
    return "\n".join(lines)


def summary(df: pd.DataFrame) -> str:
    types = ["Free swing", "Two-tone", "Fading", "Mass step"]
    obs = ["A", "B", "C", "D", "E"]
    out: List[str] = ["Rig velocity noise, lag, bias and tracking (README §12.5.4)", ""]
    pub = "as published: "
    five = df[df.run.isin(NOISE_RUNS)]
    out.append("1. Noise above 10 Hz [mrad/s] and chattering ratio, pendulum, five runs, from 0.1 s (range over the runs)")
    for m in ESTIMATORS:
        f = five[five.model == m]
        out.append(f"   {LABEL.get(m, m):32s} {1e3 * f[pub + 'th noise >10Hz'].min():6.1f} - {1e3 * f[pub + 'th noise >10Hz'].max():6.1f}"
                   f"   chatter {f[pub + 'th chatter ratio'].min():5.2f} - {f[pub + 'th chatter ratio'].max():5.2f}"
                   + (f"   (aligned: {1e3 * f['aligned: th noise >10Hz'].min():.1f} - {1e3 * f['aligned: th noise >10Hz'].max():.1f},"
                      f" chatter {f['aligned: th chatter ratio'].min():.2f} - {f['aligned: th chatter ratio'].max():.2f})" if m in obs else ""))
    a = five[(five.model == "A") & five.run.str.contains("freeswing")]
    out.append(f"   A on the free swing: {1e3 * a[pub + 'th noise >10Hz'].iloc[0]:.1f}")
    out.append(f"   cart, observers, above 10 Hz [mm/s]: {1e3 * five[five.model.isin(obs)][pub + 'x noise >10Hz'].min():.2f} - "
               f"{1e3 * five[five.model.isin(obs)][pub + 'x noise >10Hz'].max():.2f}")
    _, runs = load_folder(DATA)
    ref_hf = {}
    for r in runs:                       # the reference itself above 10 Hz, second half (no replay needed)
        if r.role in ("train", "test"):
            d = as_dataset(r)
            ref_hf.setdefault(run_type(r.name), []).append(float(np.std(filtfilt(HI_B, HI_A, d.velocities[:, 1])[d.t >= 0.5 * d.t[-1]])))
    med = {k: 1e3 * float(np.median(v)) for k, v in ref_hf.items()}
    out.append("   zero-phase reference above 10 Hz, second half, median per run type [mrad/s]: "
               + ", ".join(f"{k} {v:.2f}" for k, v in sorted(med.items())))
    for timing in TIMINGS:
        p = f"{timing}: "
        out += ["", f"2. Pendulum velocity error, second half, median per run type [mrad/s], {timing.upper()}"]
        for part in ("total", "<10Hz", ">10Hz"):
            out += [f"   {part}", table(df, p + "th " + part, ESTIMATORS, types, fmt="{:.1f}")]
        out += [f"   gain", table(df, p + "th gain", ESTIMATORS, types, scale=1, fmt="{:.2f}"),
                f"   lag [ms]", table(df, p + "th lag ms", ESTIMATORS, types, scale=1, fmt="{:.0f}"),
                f"   mean error [mrad/s], observers", table(df, p + "th mean", obs, types, fmt="{:.2f}"),
                f"3. Position tracking y - x_hat_1, second half, median per run type, {timing.upper()}",
                "   pendulum [mrad]", table(df, p + "th tracking y-xhat", obs, types, fmt="{:.2f}"),
                "   cart [mm]", table(df, p + "x tracking y-xhat", obs, types, fmt="{:.2f}")]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary-only", action="store_true", help="rebuild summary.txt from runs.csv")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        _, runs = load_folder(DATA)
        names = [r.name for r in runs if r.role in ("train", "test")]
        jobs = [(n, m) for m in reversed(ESTIMATORS) for n in names]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(job, jobs))
        print(f"{len(jobs)} replays in {time.time() - t0:.0f} s")
        pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
    text = summary(pd.read_csv(OUT / "runs.csv"))
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
