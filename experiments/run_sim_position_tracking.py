#!/usr/bin/env python3
"""
Position tracking in simulation (README §11.2, "Position tracking").

Observers A-E on the shared benchmark's scenarios S1-S3, with its settings (make_observer defaults),
5 seeds, cold start, scored over each scenario's steady window:
    y - x_hat_1      the observer's own position error (measurement minus estimate),
    true - x_hat_1   the estimate against the true position,
    y - true         the sensor noise alone,
for the pendulum angle and the cart. The steady velocity RMSE is printed too, as a check against the
table of README §11.2. Estimates are scored "as published" and "aligned" (analysis_common.py).

Usage:   python experiments/run_sim_position_tracking.py [--workers 8]     (about 15 min on 8 cores)
Outputs: results/sim_position_tracking/{runs.csv, summary.txt}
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
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from analysis_common import TIMINGS, replay, rms, timed  # noqa: E402
from src.benchmark.models import make_observer  # noqa: E402
from src.benchmark.scenarios import STEADY_WINDOW, TRAINING  # noqa: E402

OUT = ROOT / "results" / "sim_position_tracking"
MODELS = ("A", "B", "C", "D", "E")
SEEDS = range(5)


def job(args: Tuple[str, str, int]) -> Dict[str, Any]:
    s, model, seed = args
    t0 = time.time()
    d = TRAINING[s](seed)
    est, _ = replay(make_observer(model, d, seed), d.meas, d.u)
    a, b = STEADY_WINDOW[s]
    m = (d.t >= a) & (d.t < b)
    row: Dict[str, Any] = {"scenario": s, "model": model, "seed": seed}
    for timing, e in timed(est).items():
        pos, vel = e[:, [0, 2]], e[:, [1, 3]]
        for j, ch in ((1, "th"), (0, "x")):
            row[f"{timing}: {ch} y - x_hat"] = rms((d.meas[:, j] - pos[:, j])[m])
            row[f"{timing}: {ch} true - x_hat"] = rms((d.positions[:, j] - pos[:, j])[m])
            row[f"{timing}: {ch} vel rmse"] = rms((vel[:, j] - d.velocities[:, j])[m])
    for j, ch in ((1, "th"), (0, "x")):
        row[f"{ch} y - true"] = rms((d.meas[:, j] - d.positions[:, j])[m])
    row["seconds"] = time.time() - t0
    return row


def summary(df: pd.DataFrame) -> str:
    out = ["Position tracking in simulation (README §11.2), steady window, median over 5 seeds", ""]
    med = df.groupby(["model", "scenario"]).median(numeric_only=True)
    sc = ["S1", "S2", "S3"]
    for timing in TIMINGS:
        out.append(f"=== {timing.upper()} ===")
        for ch, unit, sf in (("th", "mrad", 1e3), ("x", "mm", 1e3)):
            out.append(f"{'pendulum' if ch == 'th' else 'cart'} [{unit}]   y - x_hat: S1 S2 S3 | true - x_hat: S1 S2 S3")
            for mdl in MODELS:
                ya, ta = med[f"{timing}: {ch} y - x_hat"].to_dict(), med[f"{timing}: {ch} true - x_hat"].to_dict()
                a = [sf * float(ya[(mdl, s)]) for s in sc]
                b = [sf * float(ta[(mdl, s)]) for s in sc]
                out.append(f"  {mdl}  " + " ".join(f"{v:7.2f}" for v in a) + "  | " + " ".join(f"{v:7.2f}" for v in b))
            n = [sf * df[(df.model == 'E') & (df.scenario == s)][f"{ch} y - true"].median() for s in sc]
            out.append("  sensor noise y - true  " + " ".join(f"{v:7.3f}" for v in n))
        out.append("steady theta_dot RMSE [rad/s] (check against README §11.2)")
        for mdl in MODELS:
            out.append(f"  {mdl}  " + " ".join(f"{med.loc[(mdl, s), f'{timing}: th vel rmse']:.4f}" for s in sc))
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        jobs = [(s, m, seed) for m in ("B", "E", "D", "A", "C") for s in TRAINING for seed in SEEDS]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(job, jobs))
        print(f"{len(jobs)} runs in {time.time() - t0:.0f} s")
        pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
    text = summary(pd.read_csv(OUT / "runs.csv"))
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
