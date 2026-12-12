#!/usr/bin/env python3
"""
Stage A: train Approach E on one swing-up recording and export its frozen parameters for the rig.

E with the rig settings of experiments/run_rig_evaluation.py (seed 0) and the recommended normalized
instantaneous law (gain_norm="inertia", README section 10.9) learns online from the start of the recording
and STOPS LEARNING AT THE CATCH (first sample with the wrapped angle within 0.2 rad of upright), as
experiments/run_swingup_training.py --freeze-at-catch E does. Its parameters at that moment, in the
rigid-pendulum form (scripts/rig/frozen_observer.physical), are written as a MATLAB file in exactly the
format of scripts/rig/frozen_e_params.m: the 17x1 vector p_obs, same names, units and order, for
scripts/rig/obs_step.m.

Usage:
    python stage_a/train_export.py run17_swingup_trial2              # writes stage_a/frozen_e_params_swingup.m
    python stage_a/train_export.py run17_swingup_trial2 --out other.m
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "experiments", ROOT / "scripts" / "rig"):
    sys.path.insert(0, str(p))

from analysis_common import rig_observer  # noqa: E402
from frozen_observer import check_against_repo, physical  # noqa: E402
from run_online_vs_frozen import set_learning  # noqa: E402
from run_swingup_training import load_source, restart_stream  # noqa: E402
from src.benchmark.scenarios import DT  # noqa: E402
from src.rig.rig_data import load_metadata  # noqa: E402

RIG = ROOT / "data" / "rig"
NAMES = ["W11_1", "W11_cos", "W11_sin", "W12_1", "W12_cos", "W12_sin", "W22_1", "W22_cos", "W22_sin",
         "w_cos", "w_sin", "dv_x", "dv_th", "dc_x", "dc_th", "f0", "k_u"]
GAIN_NORM = "inertia"


def train(recording: str) -> Tuple[Any, Dict[str, Any]]:
    """E (rig settings, seed 0, gain_norm="inertia") trained on `recording` and frozen at its catch.
    Returns the observer (learning off) and info: the catch time and the learned parameters."""
    S = load_source(recording)
    meas, u, t = S["meas"], S["u"], S["t"]
    obs = rig_observer("E", S["data"], load_metadata(RIG), seed=0)
    obs.config.gain_norm = GAIN_NORM
    obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]))
    k_catch = S["k_catch"]
    if k_catch is None:
        raise SystemExit(f"{recording}: no catch (the wrapped angle never comes within 0.2 rad of upright)")
    paused = False
    for k in range(k_catch):                  # learning stops at the catch: nothing after it is needed
        p = any(a <= t[k] < b for a, b in S["pauses"])
        if p != paused:
            set_learning(obs, not p)
            if not p:
                restart_stream(obs)
            paused = p
        e = obs.update(meas[k], u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3:
            raise SystemExit(f"{recording}: E diverged at {t[k]:.3f} s while learning")
    set_learning(obs, False)
    return obs, {"recording": recording, "catch [s]": float(t[k_catch]), "k_catch": int(k_catch),
                 "p_learned": obs.theta.copy(), "physical": obs.physical_parameters()}


def write_m(p: np.ndarray, recording: str, catch_s: float, path: Path) -> None:
    """p_obs in the format of scripts/rig/frozen_e_params.m (frozen_observer.export)."""
    lines = [f"% Frozen Approach-E model parameters, learned by E (rig settings, seed 0, gain_norm=\"inertia\") on",
             f"% {recording} up to its catch ({catch_s:.3f} s), in the rigid-pendulum form: identical to the learned",
             "% model at the hanging position, and right near upright (m12 = ml cos(theta)). Use for hanging and",
             "% balancing alike. Written by stage_a/train_export.py. Order: see scripts/rig/frozen_observer.py.",
             f"% Rigid-pendulum values: M+m {p[0]:.4g} kg, ml {p[4]:.4g} kg m, I+ml^2 {p[6]:.4g} kg m^2, mgl {p[9]:.4g} N m,",
             f"%   cart viscous {p[11]:.4g} N s/m, Coulomb {p[13]:.4g} N, constant force {p[15]:.4g} N, drive compensation {p[16]:.4g} N",
             "p_obs = [ ..."]
    lines += [f"  {v:+.12e} ; ... % {nm}" for v, nm in zip(p, NAMES)]
    lines += ["];"]
    path.write_text("\n".join(lines) + "\n")


def read_m(path: Path) -> np.ndarray:
    """p_obs back from a file written by write_m (or scripts/rig/frozen_e_params.m)."""
    vals = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith(("+", "-")) and "% " in s:
            vals.append(float(s.split(";")[0]))
    if len(vals) != len(NAMES):
        raise ValueError(f"{path}: {len(vals)} values, expected {len(NAMES)}")
    return np.array(vals)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", help="a recording in data/rig_2026-12-03, e.g. run17_swingup_trial2")
    ap.add_argument("--out", type=Path, default=HERE / "frozen_e_params_swingup.m")
    a = ap.parse_args()
    obs, info = train(a.recording)
    p = physical(obs.theta)
    err = check_against_repo(p)
    write_m(p, a.recording, info["catch [s]"], a.out)
    back = read_m(a.out)
    print(f"trained on {a.recording}, frozen at the catch ({info['catch [s]']:.3f} s); gain_norm={GAIN_NORM}")
    print("learned (physical reading):", {k: round(v, 4) for k, v in info["physical"].items()})
    print(f"model check against LinearELModel: max relative error {err:.2e}")
    print(f"wrote {a.out}; read back: max relative difference {np.max(np.abs(back - p) / np.maximum(np.abs(p), 1e-300)):.1e}")


if __name__ == "__main__":
    main()
