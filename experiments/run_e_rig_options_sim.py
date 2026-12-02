#!/usr/bin/env python3
"""
E with its rig settings on the simulated benchmark (README §11.8).

E on S1-S3, 5 seeds, cold start, in the harness of experiments/run_shared_benchmark.py (same
scenarios, windows and held-out tests), with:
    E                       simulation settings (the shared benchmark's E)
    + coupling              coupling_from_pendulum (the coupling from the pendulum's own equation)
    + learned scale         learn_gravity_scale (the gravity scale learned online)
    + both                  both
    + both, start 2.5       both, the learned scale started at 2.5 1/s^2 instead of 5
    rig preset              the full preset of experiments/run_rig_evaluation.py (+ constant cart force,
                            force along the command, inertia leakage 1/s, inertia margin 0.02, no
                            change detection)
Velocity RMSE over the steady window, the start-up window 0.1-5 s and S2's post-step window, scored
"as published" and "aligned" (analysis_common.py); held-out one-step and 0.5 s NMSE of the frozen
model (no timing involved); the learned gravity scale.

Usage:   python experiments/run_e_rig_options_sim.py [--workers 8]     (about 30 min on 8 cores)
Outputs: results/e_rig_options_sim/{velocity.csv, prediction.csv, summary.txt}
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from analysis_common import TIMINGS, replay, rms, timed  # noqa: E402
from src.benchmark.models import make_observer, make_twin, twin_metrics  # noqa: E402
from src.benchmark.scenarios import STEADY_WINDOW, TRAINING, held_out_tests  # noqa: E402
from src.observers.hybrid_observer import HybridObserver, HybridObserverConfig  # noqa: E402

OUT = ROOT / "results" / "e_rig_options_sim"
T_SKIP = 0.1
VARIANTS: Dict[str, Any] = {
    "E (simulation settings)": {},
    "+ coupling from the pendulum": {"coupling_from_pendulum": True},
    "+ learned gravity scale": {"learn_gravity_scale": True},
    "+ both": {"coupling_from_pendulum": True, "learn_gravity_scale": True},
    "+ both, scale started at 2.5": "start2.5",
    "Full rig preset": {"constant_force": True, "command_sign_force": True, "inertia_leakage": 1.0, "inertia_margin": 0.02,
                        "change_detection": False, "coupling_from_pendulum": True, "learn_gravity_scale": True},
}
TWIN_METRICS = ("one-step NMSE x_ddot", "one-step NMSE theta_ddot", "0.5 s NMSE x", "0.5 s NMSE theta")


def job(args: Tuple[str, str, int]) -> List[Dict[str, Any]]:
    scenario, variant, seed = args
    t0 = time.time()
    data = TRAINING[scenario](seed)
    opts = VARIANTS[variant]
    if opts == "start2.5":
        obs = HybridObserver(HybridObserverConfig(seed=seed, gravity_scale=2.5, gravity_scale_auto=True, coupling_from_unactuated=True))
    else:
        obs = make_observer("E", data, seed, **opts)
    est, blew = replay(obs, data.meas, data.u)
    t = data.t
    windows = {"steady": STEADY_WINDOW[scenario], "transient": (T_SKIP, 5.0)}
    if data.shift_time is not None:
        windows["post-step"] = (data.shift_time, data.shift_time + 5.0)
    row: Dict[str, Any] = {"kind": "velocity", "scenario": scenario, "variant": variant, "seed": seed, "diverged": float(blew is not None)}
    for timing, e in timed(est).items():
        for wname, (a, b) in windows.items():
            m = (t >= a) & (t < b)
            row[f"{timing}: th_dot RMSE {wname}"] = rms((e[:, 3] - data.velocities[:, 1])[m])
            row[f"{timing}: x_dot RMSE {wname}"] = rms((e[:, 1] - data.velocities[:, 0])[m])
    row["final gravity scale"] = float(getattr(obs, "gravity_scale_now", np.nan))
    changes = getattr(obs, "gravity_scale_changes", [])
    row["first re-set [s]"] = float(changes[0][0]) if changes else np.nan
    row["seconds"] = time.time() - t0
    rows = [row]
    if blew is None:
        twin = make_twin(obs)
        for test in held_out_tests(data.params_final):
            r: Dict[str, Any] = {"kind": "prediction", "scenario": scenario, "variant": variant, "seed": seed, "test": test.name}
            try:
                r.update(twin_metrics(twin, test))
            except (FloatingPointError, np.linalg.LinAlgError):
                r.update({k: np.nan for k in TWIN_METRICS})
            rows.append(r)
    return rows


def summary(v: pd.DataFrame, p: pd.DataFrame) -> str:
    order = list(VARIANTS)
    out = ["E with its rig settings on S1-S3 (README §11.8), median over 5 seeds", ""]
    for timing in TIMINGS:
        cols = []
        for w, scs in (("steady", ("S1", "S2", "S3")), ("transient", ("S1", "S2", "S3")), ("post-step", ("S2",))):
            for s in scs:
                cols.append((f"{w} {s}", v[v.scenario == s].groupby("variant")[f"{timing}: th_dot RMSE {w}"].median()))
        t = pd.DataFrame(dict(cols)).reindex(order)
        out += [f"theta_dot RMSE [rad/s], {timing}", t.to_string(float_format=lambda x: f"{x:.4f}"), ""]
    cols = []
    for metric in ("one-step NMSE theta_ddot", "0.5 s NMSE theta", "one-step NMSE x_ddot"):
        for s in ("S1", "S2", "S3"):
            cols.append((f"{metric} {s}", p[p.scenario == s].groupby("variant")[metric].median()))
    t = pd.DataFrame(dict(cols)).reindex(order)
    out += ["held-out prediction, median over 4 held-out inputs x 5 seeds", t.to_string(float_format=lambda x: f"{x:.2g}"), ""]
    g = v.groupby("variant")
    out += ["learned gravity scale: final value and first re-set time (min-max over scenarios and seeds)",
            pd.DataFrame({"final min": g["final gravity scale"].min(), "final max": g["final gravity scale"].max(),
                          "first re-set min [s]": g["first re-set [s]"].min(), "first re-set max [s]": g["first re-set [s]"].max()})
            .reindex(order).to_string(float_format=lambda x: f"{x:.2f}")]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    if not a.summary_only:
        jobs = [(s, var, seed) for s in TRAINING for var in VARIANTS for seed in range(5)]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            rows = [r for rs in ex.map(job, jobs) for r in rs]
        print(f"{len(jobs)} runs in {time.time() - t0:.0f} s")
        df = pd.DataFrame(rows)
        df[df.kind == "velocity"].to_csv(OUT / "velocity.csv", index=False)
        df[df.kind == "prediction"].to_csv(OUT / "prediction.csv", index=False)
    text = summary(pd.read_csv(OUT / "velocity.csv"), pd.read_csv(OUT / "prediction.csv"))
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
