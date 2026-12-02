#!/usr/bin/env python3
"""
Position (tracking) error of observers A-E on the rig recordings, matching README §12.5.4's velocity table.

Every observer is built exactly as in experiments/run_rig_evaluation.job (same make_observer call,
seed 0, same metadata), replayed on the ten identification recordings in data/rig/, and scored over
the second half of each run, the window of the velocity table:

    angle error  theta_enc - theta_hat  (RMS, mrad)
    cart error   x_enc - x_hat          (RMS, mm)
    theta_dot RMSE against the zero-phase reference (rad/s), to confirm these are the runs of §12.5.4

Values are the median over the trials of each run type (free swing x3, two-tone x3, fading x3, mass
step x1), as in §12.5.4. The encoder floors use the resolutions noted in data/rig/metadata.txt (set
as constants in summary()): 2048 counts per revolution for the angle and 1024 counts per 0.078 m for
the cart. One count's rounding RMS is
count / sqrt(12).

Usage:   python experiments/run_rig_position_error.py [--workers 8]
Outputs: results/rig_position_error/{runs.csv, summary.txt}
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.benchmark.models import make_observer  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402
from src.rig.rig_data import as_dataset, calibration_from_metadata, load_folder  # noqa: E402

DATA = ROOT_DIR / "data" / "rig"
OUT_DIR = ROOT_DIR / "results" / "rig_position_error"
MODELS = ("A", "B", "C", "D", "E")
TYPES = (("freeswing", "free swing"), ("twotone", "two-tone"), ("fading", "fading"), ("mass_step", "mass step"))


def run_type(name: str) -> str:
    for key, label in (("mass_step", "mass step"), ("freeswing", "free swing"), ("twotone", "two-tone"), ("fading", "fading")):
        if key in name:
            return label
    return name


def job(args: Tuple[str, str]) -> Dict[str, Any]:
    run_name, model = args
    meta, runs = load_folder(DATA)
    data = as_dataset(next(r for r in runs if r.name == run_name))
    # Exactly the construction of experiments/run_rig_evaluation.job (seed 0)
    wn = float(meta["pendulum_natural_frequency_rad_s"])
    cal = calibration_from_metadata(meta)
    if cal is not None:
        wn = cal["natural_frequency"]
    obs = make_observer(model, data, 0, gravity_scale=wn ** 2 if wn > 0 else None,
                        constant_force=True, command_sign_force=True, inertia_leakage=1.0,
                        inertia_margin=0.02, change_detection=False,
                        coupling_from_pendulum=True, learn_gravity_scale=True, calibration=cal)
    obs.reset(np.array([data.meas[0, 0], 0.0, data.meas[0, 1], 0.0]))
    N = len(data.t)
    est = np.full((N, 4), np.nan)
    for k in range(N):
        est[k] = obs.update(data.meas[k], data.u[k], DT)
    half = data.t >= 0.5 * data.t[-1]
    th_err = data.meas[half, 1] - est[half, 2]
    x_err = data.meas[half, 0] - est[half, 0]
    v_err = est[half, 3] - data.velocities[half, 1]
    return {"run": run_name, "type": run_type(run_name), "model": model,
            "angle error RMS [mrad]": 1e3 * float(np.sqrt(np.mean(th_err ** 2))),
            "cart error RMS [mm]": 1e3 * float(np.sqrt(np.mean(x_err ** 2))),
            "th_dot RMSE vs ref [rad/s]": float(np.sqrt(np.mean(v_err ** 2)))}


def text_table(df: pd.DataFrame, col: str, label: str, fmt: str, floor: float) -> str:
    med = df.pivot_table(index="type", columns="model", values=col, aggfunc="median").reindex(columns=list(MODELS))
    width = max(len(f"{label}, {t}") for _, t in TYPES) + 2
    lines = [" " * width + "".join(f"{m:>9s}" for m in MODELS)]
    for _, t in TYPES:
        row = med.loc[t]
        best = row.idxmin()
        cells = []
        for m in MODELS:
            mark = "*" if m == best else " "
            low = "°" if row[m] <= floor else " "
            cells.append(f"{fmt.format(row[m])}{mark}{low}".rjust(9))
        lines.append(f"{label}, {t}".ljust(width) + "".join(cells))
    return "\n".join(lines)


def summary(df: pd.DataFrame) -> str:
    a_count = 2 * np.pi / 2048 * 1e3          # mrad
    x_count = 0.078 / 1024 * 1e3              # mm
    a_floor, x_floor = a_count / np.sqrt(12), x_count / np.sqrt(12)
    vel = df.pivot_table(index="type", columns="model", values="th_dot RMSE vs ref [rad/s]", aggfunc="median").reindex(columns=list(MODELS))
    out = [
        "Rig position error, second half of each run, median over the trials of each run type (seed 0).",
        "* = lowest in the row; ° = at or below the encoder's rounding floor (one count / sqrt 12).",
        f"Angle encoder: 2048 counts/rev, one count {a_count:.3f} mrad, rounding RMS {a_floor:.3f} mrad.",
        f"Cart encoder: 1024 counts per 0.078 m, one count {x_count:.4f} mm, rounding RMS {x_floor:.4f} mm.",
        "",
        "Pendulum angle error theta_enc - theta_hat, RMS [mrad]",
        text_table(df, "angle error RMS [mrad]", "Angle error", "{:.2f}", a_floor),
        "",
        "Cart position error x_enc - x_hat, RMS [mm]",
        text_table(df, "cart error RMS [mm]", "Cart error", "{:.3f}", x_floor),
        "",
        "Check: theta_dot RMSE against the reference [rad/s] (README §12.5.4 table, same runs)",
        vel.to_string(float_format=lambda v: f"{v:.4f}"),
    ]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--summary", action="store_true", help="rebuild summary.txt from runs.csv")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.summary:
        _, runs = load_folder(DATA)
        jobs = [(r.name, m) for m in ("B", "D", "E", "C", "A") for r in runs if r.role == "train"]
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(job, jobs))
        pd.DataFrame(rows).to_csv(OUT_DIR / "runs.csv", index=False)
    text = summary(pd.read_csv(OUT_DIR / "runs.csv"))
    (OUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
