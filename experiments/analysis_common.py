"""
Shared pieces of the reproducibility scripts (run_reference_accuracy.py, run_rig_noise_lag_tracking.py,
run_sim_position_tracking.py, run_rig_friction_tests.py, run_e_rig_options_sim.py).

Timing. Every observer's update(y_k, u_k) integrates one Euler step and returns the state at the NEXT
sample, k + 1. The rest of the repository (run_shared_benchmark.py, run_rig_evaluation.py, and every
figure in README §6-§12.5) scores that return value against sample k: a 1 ms lead. The scripts here
score each replay both ways from the same estimates:
    "as published": est returned at k against sample k (reproduces the README's numbers);
    "aligned":      est returned at k against sample k + 1 (each estimate against the sample it is for).
The dirty derivative's output at k uses y_k only and needs no alignment.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import butter, filtfilt

FS = 1000.0
DT = 1.0 / FS
HI_B, HI_A = butter(4, 10.0, btype="high", fs=FS)   # 4th-order Butterworth, 10 Hz, run with filtfilt
LO_B, LO_A = butter(4, 10.0, btype="low", fs=FS)
MAXLAG = 200                                     # samples (ms) searched for the cross-correlation peak
TIMINGS = ("as published", "aligned")


def aligned(est: np.ndarray) -> np.ndarray:
    """est[k] returned by update() at sample k is the estimate of sample k + 1: shift it there."""
    out = np.full_like(est, np.nan, dtype=float)
    out[1:] = est[:-1]
    return out


def timed(est: np.ndarray) -> Dict[str, np.ndarray]:
    return {"as published": est, "aligned": aligned(est)}


def dirty(y: np.ndarray, tau: float) -> np.ndarray:
    """Dirty derivative s/(tau s + 1), forward Euler at 1 kHz, started at rest on y[0] (the rig filter)."""
    z, out = float(y[0]), np.empty(len(y))
    for k in range(len(y)):
        out[k] = (y[k] - z) / tau
        z += DT * (y[k] - z) / tau
    return out


def lag_ms(est: np.ndarray, ref: np.ndarray, maxlag: int = MAXLAG) -> float:
    """Lag [ms] at the cross-correlation peak within +-maxlag; positive = the estimate lags."""
    ok = np.isfinite(est) & np.isfinite(ref)
    e, r = est[ok] - est[ok].mean(), ref[ok] - ref[ok].mean()
    n = len(e)
    best, arg = -np.inf, 0
    for L in range(-maxlag, maxlag + 1):
        c = np.dot(e[L:], r[:n - L]) if L >= 0 else np.dot(e[:n + L], r[-L:])
        if c > best:
            best, arg = c, L
    return float(arg)


def rms(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


def error_split(est: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Total RMS error on mask, its part below 10 Hz (zero-phase low-pass of the whole error signal)
    and above, the mean error, the gain (slope of est regressed on ref) and the lag."""
    e_all = est - ref
    ok = np.isfinite(e_all)
    lo = np.full_like(e_all, np.nan)
    idx = np.flatnonzero(ok)
    lo[idx] = filtfilt(LO_B, LO_A, e_all[idx])
    m = mask & ok
    e, low = e_all[m], lo[m]
    return {"total": rms(e), "<10Hz": rms(low), ">10Hz": rms(e - low), "mean": float(np.mean(e)),
            "gain": float(np.polyfit(ref[m], est[m], 1)[0]), "lag ms": lag_ms(est[m], ref[m])}


def rig_observer(model: str, data: Any, meta: Dict[str, Any], seed: int = 0, **extra: Any) -> Any:
    """An observer with the rig settings of experiments/run_rig_evaluation.py (job)."""
    from src.benchmark.models import make_observer
    from src.rig.rig_data import calibration_from_metadata
    wn = float(meta["pendulum_natural_frequency_rad_s"])
    cal = calibration_from_metadata(meta)
    if cal is not None:
        wn = cal["natural_frequency"]
    kw: Dict[str, Any] = dict(gravity_scale=wn ** 2 if wn > 0 else None, constant_force=True, command_sign_force=True,
                              inertia_leakage=1.0, inertia_margin=0.02, change_detection=False,
                              coupling_from_pendulum=True, learn_gravity_scale=True, calibration=cal)
    kw.update(extra)
    return make_observer(model, data, seed, **kw)


def replay(obs: Any, meas: np.ndarray, u: np.ndarray, on_step: Any = None) -> Tuple[np.ndarray, float | None]:
    """Runs obs over the record; returns the raw estimates (N, 4) as update() returns them, NaN after a
    blow-up, and the time index of the blow-up (or None)."""
    N = len(meas)
    est = np.full((N, 4), np.nan)
    obs.reset(np.array([meas[0, 0], 0.0, meas[0, 1], 0.0]))
    for k in range(N):
        e = obs.update(meas[k], u[k], DT)
        if not np.all(np.isfinite(e)) or np.abs(e).max() > 1e3:
            return est, k
        est[k] = e
        if on_step is not None:
            on_step(obs, k)
    return est, None


def run_type(name: str) -> str:
    for key, label in (("mass_step", "Mass step"), ("freeswing", "Free swing"), ("twotone", "Two-tone"),
                       ("fading", "Fading"), ("heldout", "Held-out"), ("deadzone", "Staircase"), ("rest", "Rest")):
        if key in name:
            return label
    return name
